"""One reader call per deployed decision. Generate paired labels offline."""
import hashlib,json,math,random,re,sqlite3,sys,time
from collections import Counter
from pathlib import Path
import numpy as np
from utility_data import ROOT

LETTERS = 'ABCD'


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def clean(s):
    return ' '.join(s.split())


def unpack(name,r):
    if name=='science':
        return r['question'],[r['correct_answer']]+[r['distractor'+str(j)] for j in range(1,4)],0,r['support']
    if name=='reading':
        return r['question'],r['options'],LETTERS.index(r['answer']),r['article']
    if name=='book':
        return r['question_stem'],r['choices']['text'],r['choices']['label'].index(r['answerKey']),r['fact1']
    opts = ['yes','no','maybe']
    return r['question'],opts,opts.index(r['final_decision']),' '.join(r['context']['contexts'])


def words(s):
    return re.findall(r'\w{2,}',s.casefold())


def overlap(a,b):
    return len(a&b)/max(1,len(a))


def features(q,opts,doc,scores):
    a = set(words(q))
    b = set(words(doc))
    qterms = {w for w in a if len(w)>=4}
    c = [set(words(x))-a for x in opts]
    matches = sorted([overlap(t,b) for t in c],reverse=True)
    phrases = lambda s:set(zip(words(s),words(s)[1:]))
    window = words(doc)
    peak = max([overlap(qterms,set(window[i:i+28])) for i in range(0,len(window),12)]+[0])
    return [overlap(a,b),overlap(qterms,b),overlap(phrases(q),phrases(doc)),peak,
            matches[0],matches[0]-matches[1],sum(matches)/len(matches),
            math.log1p(scores[0]),1-scores[1]/max(1e-8,scores[0]),
            math.log1p(len(a)),math.log1p(len(window)),math.log1p(sum(map(len,c))),
            overlap(set.union(*c),b),len(a&b)/max(1,len(b))]


def bank(docs):
    db = sqlite3.connect(':memory:')
    db.execute('create virtual table docs using fts5(text)')
    db.executemany('insert into docs values (?)',((d,) for d in docs))
    db.commit()
    db.execute('pragma query_only=on')
    return db


def match(db,q,opts):
    keys = list(dict.fromkeys(words(' '.join([q]+opts))))[:64]
    hits = list(db.execute('select text,rank from docs where docs match ? order by rank,rowid limit 2',
                           (' OR '.join('"'+w+'"' for w in keys),))) if keys else []
    hits += [('',0.),('',0.)]
    doc = hits[0][0]
    scores = [-v for _,v in hits[:2]]
    if len(doc)>520:
        chunks = [doc[i:i+520] for i in range(0,len(doc),300)]
        doc = max(chunks,key=lambda s:len(set(words(s))&set(keys)))
    return doc,features(q,opts,doc,scores),hits[0][0]


def cases(name,n,coverage=.65):
    import pyarrow.parquet as pq
    if name=='dream':
        from utility_data import dialogue
        records = [(r['question'],r['choice'],r['choice'].index(r['answer']),' '.join(lines))
                   for lines,qs,_ in dialogue() for r in qs if r['answer'] in r['choice']]
    else:
        raw = pq.read_table(ROOT/(name+'.parquet')).to_pylist()
        records = [unpack(name,r) for r in raw]
    docs = sorted({clean(r[3]) for r in records if clean(r[3])})
    kept = [s for s in docs if int(digest('bank91'+s)[:8],16)/2**32<coverage]
    db = bank(kept)
    print('sealed',name,len(kept),len(docs),flush=True)
    used,seen = set(),set()
    for q,choices,correct,source in sorted(records,key=lambda r:digest('draw19'+r[0])):
        source = clean(source)
        if not source or source in used or clean(q) in seen or len(set(choices))!=len(choices):
            continue
        order = list(range(len(choices)))
        random.Random(digest(q)).shuffle(order)
        opts = [clean(choices[j]) for j in order]
        if len(q)+sum(map(len,opts))>560:
            continue
        used.add(source)
        seen.add(clean(q))
        start = time.perf_counter()
        doc,x,full = match(db,q,opts)
        search_ms = (time.perf_counter()-start)*1000
        meta = dict(id=digest(clean(q)),source=digest(source),candidate=digest(full),hit=int(source==full),
                    x=[round(v,6) for v in x],lookup=round(search_ms,4))
        yield meta,clean(q),opts,order.index(correct),doc
        if len(used)>=n:
            break
    db.close()
    assert len(used)==n


def prompt(q,opts,doc):
    suffix = '\n'.join(k+'. '+v for k,v in zip(LETTERS,opts))
    return ('Context: '+doc+'\n' if doc else '')+q+'\n'+suffix+'\nAnswer with the letter of the correct option.'


class Reader:
    def __init__(self,name):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        p = ROOT/name
        self.tok = Tokenizer.from_file(str(p/'tokenizer.json'))
        self.labels = [self.tok.encode(k).ids[0] for k in LETTERS]
        session = ort.SessionOptions()
        session.intra_op_num_threads = 4
        session.inter_op_num_threads = 1
        def load(which):
            return ort.InferenceSession(str(p/'onnx'/(which+'_model_quantized.onnx')),session,
                                        providers=['CPUExecutionProvider'])
        self.encode,self.decode = load('encoder'),load('decoder')

    def __call__(self,text,k):
        ids = np.array([self.tok.encode(text).ids],dtype=np.int64)
        mask = np.ones_like(ids)
        h, = self.encode.run(None,dict(input_ids=ids,attention_mask=mask))
        z, = self.decode.run(['logits'],dict(input_ids=np.zeros((1,1),np.int64),
                  encoder_attention_mask=mask,encoder_hidden_states=h))
        return z[0,0,self.labels[:k]],ids.size


def measure(reader,case,j):
    row,q,opts,y,doc = case
    for key in (['off','on'] if j%2 else ['on','off']):
        begin = time.perf_counter()
        z,n = reader(prompt(q,opts,doc if key=='on' else ''),len(opts))
        ms = (time.perf_counter()-begin)*1000
        p = np.exp(z-z.max())
        p /= p.sum()
        row[key] = dict(ok=int(z.argmax()==y),prob=round(float(p[y]),6),tokens=n,ms=round(ms,4))
    if getattr(reader,'hard_choice',False):
        for arm in ('on','off'):
            del row[arm]['prob']
    return row


def run(reader_name,reader,domains,root=Path('results')):
    for domain in domains:
        n = {'science':1200,'dream':576}.get(domain,256)
        with (root/('utility_'+reader_name+'_'+domain+'.jsonl')).open('w') as f:
            for j,case in enumerate(cases(domain,n)):
                r = measure(reader,case,j)
                print(json.dumps(r,separators=(',',':')),file=f,flush=True)
                if j%200==0:
                    print(domain,j,r['off'],r['on'],flush=True)


if __name__=='__main__':
    name = sys.argv[1]
    reader = Reader(name)
    reader('Warm up',4)
    run(name,reader,sys.argv[2:])

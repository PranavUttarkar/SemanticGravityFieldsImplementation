"""Real sparse KV baselines on one shared natural QA context."""
import json,random,sys
from statistics import mean
from shared_qa import clean,sources
from page_trial import digest,metrics


def build(model):
    squad,hot = sources()
    rng = random.Random(803721)
    groups = rng.sample(hot,16)
    def entry(t,text):
        return 'Entry\n'+clean(t)+'\n'+clean(text)+'\n\n'
    docs = list(dict.fromkeys(entry(t,''.join(ss)) for d in groups for t,ss in d['context']))
    pool = [(d['title'].replace('_',' '),p) for d in squad for p in d['paragraphs']]
    rng.shuffle(pool)
    paras = []
    size = sum(len(model.ids(s)) for s in docs)
    for title,p in pool:
        if size>=32768 and len(paras)>=16:
            break
        doc = entry(title,p['context'])
        docs.append(doc)
        size += len(model.ids(doc))
        paras.append(p)
    rng.shuffle(docs)
    body = ''.join(docs)
    def reveal():
        draw = random.Random(981155)
        options = [[q for q in p['qas'] if q['answers']] for p in paras]
        for qs,d in zip(draw.sample([qs for qs in options if qs],16),groups):
            q = draw.choice(qs)
            yield q['question'],[a['text'] for a in q['answers']]
            yield d['question'],[d['answer']]
    return body,len(model.ids(body)),reveal


def shared(model):
    from page_trial import corpus,reveal
    body,n,chosen = corpus(model)
    return body,n,lambda: [(q,refs) for q,refs,_ in reveal(chosen)]


def evaluate(model,large=False):
    from fanout import run
    body,n,reveal = shared(model) if large else build(model)
    sha = digest(body)
    output = 'natural4' if large else 'natural'
    cases = []
    def questions():
        cases.extend(reveal())
        return cases
    with open('/kaggle/working/'+output+'.jsonl','x') as f:
        def emit(r):
            i = r['index']
            q,refs = cases[i]
            assert digest(q)==r['question_hash']
            r.update(source=sha,task='hotpot' if i%2 else 'squad',**metrics(r['answer'],refs))
            print(json.dumps(r),file=f,flush=True)
            print(i,r['method'],r['score'],flush=True)
        run(model,body,n,questions,emit,sparse='sink' if large else True,limit=64,unified=True,learn='cascade')


def audit(path):
    from support_check import Tokens
    large = 'natural4' in path
    body,n,reveal = shared(Tokens()) if large else build(Tokens())
    sha = digest(body)
    cases = list(reveal())
    rows = list(map(json.loads,open(path,encoding='utf8')))
    methods = ('sink','unified') if large else ('sink','quest','unified')
    assert len(rows)==len(cases)*len(methods)
    for method in methods:
        arm = sorted((r for r in rows if r['method']==method),key=lambda r:r['index'])
        assert [r['index'] for r in arm]==list(range(len(cases)))
        for (q,refs),r in zip(cases,arm):
            assert r['source']==sha and r['actual']==n and r['question_hash']==digest(q)
            assert all(r[k]==v for k,v in metrics(r['answer'],refs).items())
        print(method,n,arm[0]['setup'],arm[0]['resident'],arm[0]['disk'],
              mean(r['total'] for r in arm),max(r['active'] for r in arm),
              [sum(r[k] for r in arm[j::2]) for k in ('score','em') for j in range(2)])


if __name__=='__main__':
    audit(sys.argv[1])

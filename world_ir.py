"""Zero-shot BEIR transfer. One fixed candidate pool per query."""
import hashlib,json,math,re,sys,time,zipfile
from contextlib import closing
from pathlib import Path
from binding_export import Core,anchors
from learned_pages import Evidence
from doc_memory import ParagraphMemory,BM25
from setup_data import download

SHA = dict(scifact='536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165',
           nfcorpus='efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b',
           scidocs='96640201687767c9b1fcc5af7a80b90fb325b37fa25329c2586c25edcfa17ef1')


def score(ids,gold):
    def dcg(v):
        return sum(x/math.log2(j+2) for j,x in enumerate(v[:10]))
    return round(dcg([gold.get(i,0) for i in ids])/dcg(sorted(gold.values(),reverse=True)),6)


SHA.update(arguana='cfdf79adce27a401b3cd3ea267903134dbfab2c6afeb95d7fe5724a00bf7557b',
           fiqa='32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02')


def data(name):
    file = Path('runs',name+'.zip')
    download('https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/'+name+'.zip',file)
    assert hashlib.sha256(file.read_bytes()).hexdigest()==SHA[name]
    with zipfile.ZipFile(file) as z:
        def load(s):
            return {r['_id']:r for r in map(json.loads,z.open(name+'/'+s+'.jsonl'))}
        docs = load('corpus')
        queries = load('queries')
        gold = {}
        for line in z.read(name+'/qrels/test.tsv').decode().splitlines()[1:]:
            q,i,g = line.split()
            if int(g)>0:
                gold.setdefault(q,{})[i] = int(g)
    def clean(s):
        return ' '.join(s.split()).replace('\0','')
    texts = [clean(d['title'])+'\n'+clean(d['text']) for d in docs.values()]
    ids = list(docs)
    return texts,ids,queries,gold


def run(name):
    texts,ids,queries,gold = data(name)
    core = Core('invented')
    with closing(ParagraphMemory(texts)) as store, closing(BM25('')) as bm:
        bm.db.execute('PRAGMA query_only=off')
        bm.db.executemany('INSERT INTO docs VALUES(?)',((s,) for s in texts))
        bm.db.commit()
        with open('results/world_'+name+'.jsonl','w') as f:
            for q,g in gold.items():
                query = queries[q]['text']
                t = time.perf_counter()
                tokens = list(dict.fromkeys(re.findall(r'\w{2,}',query.lower())))[:64]
                sql = 'SELECT rowid FROM docs WHERE docs MATCH ? ORDER BY rank LIMIT 10'
                base = [ids[j-1] for j, in bm.db.execute(sql,(' OR '.join('"'+w+'"' for w in tokens),))] if tokens else []
                b = time.perf_counter()
                e = Evidence(store,query)
                pool,x = e.expand(anchors)
                ranked = [ids[j] for _,j in sorted(zip(core(x),pool),reverse=True)] if pool else []
                end = time.perf_counter()
                row = dict(id=q,bm=score(base,g),core=score(ranked,g),bm_ms=round((b-t)*1000,3),
                           core_ms=round((end-b)*1000,3),disk=store.disk+5474,bm_disk=bm.db.execute('PRAGMA page_count').fetchone()[0]*bm.db.execute('PRAGMA page_size').fetchone()[0])
                union = sorted(dict.fromkeys(base+ranked),key=lambda i:-sum(1/(10+s.index(i)) for s in [base,ranked[:10]] if i in s))
                row['fusion'] = score(union,g)
                f.write(json.dumps(row)+'\n')
    print(name,len(gold),flush=True)


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)

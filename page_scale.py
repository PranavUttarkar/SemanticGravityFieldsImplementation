"""Disjoint large retrieval evaluation. No LM inference or answer generation."""
from pathlib import Path
import json,sys,time
from statistics import mean
from math import comb
from page_trial import reveal,rank,LearnedPages,BM25,METHODS,digest,corpus
from support_check import Tokens


def analyze(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    assert len({r['id'] for r in rows})==len(rows)
    for task in ('squad','hotpot'):
        group = [r for r in rows if r['task']==task]
        print(task,len(group))
        for method in METHODS+['adaptive']:
            arm = [r[method] for r in group]
            print(method,*[round(mean(a[k] for a in arm),4) for k in ('all','recall','tokens','count')])
            wins = sum(r['linked']['all']>r[method]['all'] for r in group)
            losses = sum(r['linked']['all']<r[method]['all'] for r in group)
            n = wins+losses
            print(wins,losses,min(1,2*sum(comb(n,k) for k in range(min(wins,losses)+1))/2**n))


def run(path,dev=False):
    m = Tokens()
    cache = Path('runs/pagecache.json')
    if cache.exists():
        body,n,c = json.loads(cache.read_text())
        chosen = set(map(tuple,c))
    else:
        body,n,chosen = corpus(m)
    pages,bm25 = LearnedPages(body),BM25(body)
    cases = reveal(chosen,dev=dev,large=not dev)
    assert len(cases)==(400 if dev else 2000)
    print(n,len(cases),digest(body),flush=True)
    start = time.monotonic()
    with open(path,'x') as f:
        for i,(q,refs,gold) in enumerate(cases):
            r = dict(id=digest(q),task='hotpot' if i%2 else 'squad')
            def measure(hits):
                return dict(all=int(gold<=set(hits)),recall=len(gold&set(hits))/len(gold),
                            tokens=sum(min(180,len(m.ids(doc+'\n\n'))) for doc in hits),count=len(hits))
            for method in METHODS[:-1]:
                r[method] = measure(rank(bm25 if method=='bm25' else pages,q,method))
            top = pages.select(q)[:3]
            r['linked'] = measure([s for s,_ in top])
            r['adaptive'] = measure([s for j,(s,v) in enumerate(top) if j==0 or v>=-2.2])
            print(json.dumps(r,separators=(',',':')),file=f)
            if i%100==99:
                print(i+1,round(time.monotonic()-start),flush=True)
    pages.close()
    bm25.close()


if __name__=='__main__':
    path = sys.argv[1]
    if '--run' in sys.argv:
        run(path,'--dev' in sys.argv)
    analyze(path)

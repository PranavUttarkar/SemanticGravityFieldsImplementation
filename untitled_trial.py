"""Remove all document titles before indexing. Questions and annotations stay fixed."""
import json,sys
from pathlib import Path
from statistics import mean
from page_trial import reveal,rank,LearnedPages,BM25,digest,corpus
from support_check import Tokens
from unified import paragraphs


def run(path):
    cache = Path('runs/pagecache.json')
    if cache.exists():
        body,n,c = json.loads(cache.read_text())
        chosen = set(map(tuple,c))
    else:
        body,n,chosen = corpus(Tokens())
    raw = '\n\n'.join(p.split('\n',2)[2] for p in paragraphs(body) if p.strip())
    pages,bm = LearnedPages(raw),BM25(raw)
    print(n,pages.n,pages.disk,bm.disk,flush=True)
    cases = reveal(chosen,large=True)
    with open(path,'x') as f:
        for i,(q,_,gold) in enumerate(cases):
            needed = {doc.partition('\n')[2] for doc in gold}
            r = dict(id=digest(q),task='hotpot' if i%2 else 'squad')
            for method in ('bm25','seed','linked'):
                hits = rank(bm if method=='bm25' else pages,q,method)
                r[method] = int(needed<=set(hits))
            print(json.dumps(r),file=f)
            if i%250==249:
                print(i+1,flush=True)
    pages.close()
    bm.close()


def analyze(path):
    before = list(map(json.loads,open('results/page_scale.jsonl')))
    after = list(map(json.loads,open(path)))
    assert len(before)==len(after)==2000
    assert all(a['id']==b['id'] and a['task']==b['task'] for a,b in zip(before,after))
    for t in ('squad','hotpot'):
        for m in ('bm25','seed','linked'):
            print(t,m,mean(r[m]['all'] for r in before if r['task']==t),
                  mean(r[m] for r in after if r['task']==t))


if __name__=='__main__':
    path = 'results/untitled.jsonl'
    if '--run' in sys.argv:
        run(path)
    analyze(path)

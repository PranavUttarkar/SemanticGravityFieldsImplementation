"""Candidate budget versus paired passage recall on the development cohort."""
from statistics import mean
import json,time,sys
from pathlib import Path
from page_trial import reveal,corpus,digest
from learned_pages import Evidence,LearnedPages
from support_check import Tokens


def run(large=False):
    cache = Path('runs/pagecache.json')
    if cache.exists():
        body,n,c = json.loads(cache.read_text())
        chosen = set(map(tuple,c))
    else:
        body,n,chosen = corpus(Tokens())
    pages = LearnedPages(body)
    cases = reveal(chosen,dev=not large,large=large)
    rows = []
    for i,(q,_,gold) in enumerate(cases):
        widths = [8,32] if large else [4,8,16,32]
        k = i//2 % len(widths)
        for width in widths[k:]+widths[:k]:
            start = time.perf_counter()
            e = Evidence(pages,q,width)
            ids,features = e.expand(pages.first)
            logits = pages.second(features) if ids else []
            hits = [e.doc(j) for _,j in sorted(zip(logits,ids),reverse=True)[:3]]
            rows.append(dict(width=width,id=digest(q),task='hotpot' if i%2 else 'squad',
                             ms=1000*(time.perf_counter()-start),pages=len(e.pages),all=int(gold<=set(hits))))
    pages.close()
    for width in widths:
        arm = [r for r in rows if r['width']==width]
        print(width,mean(r['ms'] for r in arm),mean(r['pages'] for r in arm),
              [sum(r['all'] for r in arm if r['task']==t) for t in ('squad','hotpot')])
    with open('results/width_large.jsonl' if large else 'results/width.jsonl','x') as f:
        for r in rows:
            print(json.dumps(r),file=f)


if __name__=='__main__':
    run('--large' in sys.argv)

"""Audit training overlap and paired synthetic-only effects on reusable artifacts."""
import json
from pathlib import Path
import numpy as np
from fit_pages import corpus
from page_trial import reveal
from clean import digest


def audit():
    docs,pairs = corpus()
    texts = {s.split('\n')[-1].casefold() for s in docs}
    titles = {s.split('\n')[0].casefold() for s in docs if '\n' in s}
    questions = {q.casefold() for q,_ in pairs}
    cache = Path('runs/pagecache.json')
    if cache.exists():
        _,_,chosen = json.loads(cache.read_text(encoding='utf8'))
    else:
        from shared_qa import corpus as evaluation
        from support_check import Tokens
        _,_,chosen = evaluation(Tokens())
    records = []
    for q,_,gold in reveal(set(map(tuple,chosen)),large=True):
        records.append(dict(id=digest(q),question=q.casefold() in questions,
            body=any(s.split('\n')[-1].casefold() in texts for s in gold),
            title=any(s.split('\n')[0].casefold() in titles for s in gold)))
    Path('results/binding_overlap.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))


def report():
    def read(name):
        return list(map(json.loads,Path('results/binding_'+name+'.jsonl').read_text().splitlines()))
    overlap,rows = read('overlap'),read('test')
    assert len(rows)==len(overlap)==2000
    assert [r['id'] for r in rows]==[r['id'] for r in overlap]
    for task in ['squad','hotpot']:
        group = [(r,o) for r,o in zip(rows,overlap) if r['task']==task]
        print(task,{k:sum(o[k] for _,o in group) for k in ('body','title','question')})
        for clean in (False,True):
            sample = [r for r,o in group if not clean or not (o['body'] or o['title'] or o['question'])]
            def avg(name):
                return np.array([np.mean([v for k,v in r.items() if k.split('_')[0]==name]) for r in sample])
            print(len(sample),round(100*avg('bridge0').mean(),2))
            rng = np.random.default_rng(601)
            for ref in ('local0','shuffled0','large','supervised','bm25'):
                delta = avg('bridge0')-avg(ref)
                ci = np.quantile(rng.choice(delta,(5000,len(delta))).mean(1),[.025,.975])
                print(ref,round(100*delta.mean(),2),np.round(100*ci,2))


if __name__=='__main__':
    import sys
    if '--build' in sys.argv:
        audit()
    report()

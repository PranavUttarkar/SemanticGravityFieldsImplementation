"""Summarize the live run with paired question bootstrap intervals."""
import json
import numpy as np
from pathlib import Path


def report():
    rows = list(map(json.loads,Path('results/binding_fresh.jsonl').read_text().splitlines()))
    assert len(set(r['id'] for r in rows))==len(rows)==331
    rules = list(map(json.loads,Path('results/binding_rules.jsonl').read_text().splitlines()))
    print('edge',np.mean([r['edge'] for r in rules[1::2]]))
    rng = np.random.default_rng(512)
    for task in ['squad','hotpot']:
        group = [r for r in rows if r['task']==task]
        print(task,len(group))
        for name in ['bm25','core','linked']:
            hits = np.array([r[name] for r in group])
            delta = np.array([r['core'] for r in group])-hits
            interval = np.quantile(rng.choice(delta,(10000,len(delta))).mean(1),[.025,.975])
            print(name,hits.sum(),round(hits.mean()*100,2),
                  'ms',np.median([r[name+'_ms'] for r in group]),
                  'core wins/losses',sum(delta>0),sum(delta<0),
                  'gap CI',np.round(interval*100,2))


if __name__=='__main__':
    report()

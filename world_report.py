"""Summaries from row-level artifacts. All timings are machine specific."""
import json
from pathlib import Path
import numpy as np


def read(stem):
    rows = list(map(json.loads,Path('results/'+stem+'.jsonl').read_text().splitlines()))
    assert len(set(x['id'] for x in rows))==len(rows)
    return rows


def paired(a,b):
    delta = np.array(a,dtype=float)-np.array(b,dtype=float)
    rng = np.random.default_rng(6027)
    draws = rng.choice(delta,(5000,len(delta))).mean(axis=1)
    return np.round(np.array([delta.mean(),*np.quantile(draws,[.025,.975])])*100,3)


def retrieval(prefix='compiled_'):
    for name,n in [('scifact',300),('nfcorpus',323),('scidocs',1000),('arguana',1406),('fiqa',648)]:
        rows = read(prefix+name)
        assert len(rows)==n
        meta = rows[0]
        print(name,n,'bytes',meta['bytes'],meta['common']+meta['sparse_arrays'],
              'seconds',round(meta['build'],2),round(meta['sparse_build'],2))
        for method in ['sparse','fixed','learned','blend']:
            vals = [r[method] for r in rows]
            print(method,round(np.mean(vals)*100,3),np.median([r[method+'_us'] for r in rows]),
                  paired(vals,[r['sparse'] for r in rows]))
        print('blend vs fixed',paired([r['blend'] for r in rows],[r['fixed'] for r in rows]))


def changes():
    rows = read('world_switch')
    assert len(rows)==70
    for m in ('bm','learned','recent','last'):
        print(m,[sum(r[m][k] for r in rows) for k in ('first','updated','switch','stale')])
    for k in ('first','updated','switch','stale'):
        print(k,paired([r['last'][k] for r in rows],[r['bm'][k] for r in rows]))
    for kind in ('knowledge-update','single-session-user'):
        group = [r for r in read('world_persistence') if r['kind']==kind]
        print(kind,len(group))
        for m in ('bm','recent','relative','decay','last','guard'):
            print(m,[sum(r[m][k] for r in group) for k in ('first','updated','switch','stale')])
    rows = [r for r in read('world_updates') if not r['absent']]
    assert len(rows)==72
    for m in ('bm','core','push','mix'):
        print(m,[sum(r['support'][m][k] for r in rows) for k in ('new','stale','both')])


def reader(stem):
    rows = [x for x in read(stem) if not x.get('absent')]
    print(stem,len(rows),sum(r['search'] for r in rows))
    for m in ('none','bm','core','mix','push','last'):
        if m not in rows[0]:
            continue
        print(m,round(np.mean([x[m]['f1'] for x in rows])*100,2),round(np.mean([x[m]['tokens'] for x in rows]),1))
    if stem=='world_q8':
        assert len(rows)==72
        from collections import Counter
        for key in ('gate','alternative'):
            for group in (rows,rows[12:]):
                print(key,len(group),Counter(x[key] for x in group),'missed',
                      sum(r[key]=='SKIP' and r['last']['f1']>r['none']['f1'] for r in group))
        for m in ('none','bm','gate','alternative'):
            diff = [r[m]['f1'] if m in ('none','bm') else r['last' if 'SEARCH' in r[m].upper() else 'none']['f1'] for r in rows]
            print('last vs',m,paired([r['last']['f1'] for r in rows],diff))
        alt = [r['last' if 'SEARCH' in r['alternative'].upper() else 'none'] for r in rows]
        print('alternative',np.mean([r['f1'] for r in alt])*100,np.mean([s['tokens']+r['alt_tokens'] for s,r in zip(alt,rows)]))
    method = 'last' if 'last' in rows[0] else 'mix'
    selected = [r[method if r['search'] else 'none'] for r in rows]
    print('optional',round(np.mean([s['f1'] for s in selected])*100,2),
          round(np.mean([s['tokens']+r.get('gate_tokens',r.get('decision_tokens')) for s,r in zip(selected,rows)]),1))


if __name__=='__main__':
    changes()
    retrieval()
    for stem in ('world_q8','world_gpu'):
        if Path('results/'+stem+'.jsonl').exists():
            reader(stem)

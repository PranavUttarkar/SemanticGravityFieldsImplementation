"""Use every retest of the affected paths. Never select a winner per example."""
from collections import Counter
import argparse

from statistics import mean
import numpy as np
from hybrid_report import load, ruler
from reference import rows


def key(r):
    return r['task'],r['index']


def suite(transfer=False):
    # Only streams with unbroken lines of at least 65,536 characters use
    # the modified retrieval gate. Paragraph and short line paths are identical.
    base = load('transfer25' if transfer else 'dual25')
    latest = load('fresh27' if transfer else 'echo27')
    affected = {'fwe','cwe'}
    assert {r['task'] for r in latest}==affected
    assert {(r['source'],r['method']) for r in base if r['task'] in affected}=={
        (r['source'],r['method']) for r in latest}
    return [r for r in base if r['task'] not in affected]+latest


def compare(data,archive=None):
    arms = [{key(r):r for r in data if r['method']==a} for a in ('index','hybrid')]
    assert arms[0].keys()==arms[1].keys() and 2*len(arms[0])==len(data)
    keys = sorted(arms[0])
    assert all(arms[0][k]['source']==arms[1][k]['source'] for k in keys)
    print('hybrid minus index outcomes',Counter(np.sign(arms[1][k]['score']-arms[0][k]['score']) for k in keys))
    tasks = sorted(set(k[0] for k in keys))
    columns = arms + ([] if archive is None else [archive])
    scores = []
    for task in tasks:
        group = [k for k in keys if k[0]==task]
        assert len(group)==5
        scores.append([100*mean(a[k]['score'] for k in group) for a in columns])
        print(task,np.round(scores[-1],2))
    print('mean',np.round(np.mean(scores,axis=0),3))
    if archive:
        delta = np.array(scores)[:,0]-np.array(scores)[:,-1]
        boot = np.random.default_rng(3813).choice(delta,(20000,len(delta))).mean(axis=1)
        print('task bootstrap sensitivity',np.round(np.percentile(boot,[2.5,97.5]),2))
    for a in arms:
        rs = list(a.values())
        print(rs[0]['method'],'mean disk, max active KV, mean build and answer s',
              round(mean(r['disk'] for r in rs)),max(r['active'] for r in rs),
              round(mean(r['setup'] for r in rs),3),round(mean(r['total'] for r in rs),3))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--matched-only',action='store_true')
    args = parser.parse_args()
    for run,n,transfer in [('dual25',40,False),('transfer25',15,True),
                           ('echo27',10,False),('fresh27',10,True),('variants27',25,True)]:
        if transfer and args.matched_only:
            continue
        ruler(run,['index','hybrid'],n,transfer)
    official = {key(r):r for r in rows() if r['length']==4194304}
    print('matched')
    compare(suite(),official)
    if args.matched_only:
        raise SystemExit(0)
    print('transfer')
    compare(suite(True))
    print('mixed')
    compare(suite()+load('variants27'))

"""Descriptive paired comparisons. No correction for selection on development data."""
from itertools import combinations
from math import comb
from statistics import mean
import numpy as np
from audit_unified import load
from kaggle_unified import MATCHED,N
from reference import rows


def compare(name):
    data = load(name)
    if name in ('learn','offset','blind'):
        data = [r for r in data if r['task'].startswith('qa')]
    policies = {m:{(r['source'],r['question_hash'],r['index']):r for r in data if r['method']==m}
                for m in sorted({r['method'] for r in data})}
    for a,b in combinations(policies,2):
        x,y = policies[a],policies[b]
        assert len(x)+len(y)==sum(r['method'] in (a,b) for r in data)
        assert x.keys()==y.keys()
        wins = sum(x[k]['score']>y[k]['score'] for k in x)
        losses = sum(x[k]['score']<y[k]['score'] for k in x)
        n = wins+losses
        p = min(1.,2*sum(comb(n,i) for i in range(min(wins,losses)+1))/2**n)
        print(name,a,b,'wins',wins,'losses',losses,'ties',len(x)-n,'two-sided sign test',round(p,4))


def families():
    ref = {(r['task'],r['index']):r for r in rows() if r['length']==N}
    observations = [r for r in load('learn') if r['method']=='unified' and r['task'] in MATCHED]
    assert len(observations)==40
    delta = {}
    for r in observations:
        other = ref[r['task'],r['index']]
        assert other['input_sha256']==r['source']
        delta.setdefault(r['task'],[]).append(r['score']-other['score'])
    values = [mean(delta[t]) for t in MATCHED]
    draws = np.random.default_rng(2718).choice(values,(50000,8)).mean(1)
    print('matched difference, points',mean(values)*100,'family resampling range',np.percentile(draws,[2.5,97.5])*100)


if __name__=='__main__':
    import sys
    families()
    for group in sys.argv[1:] or ('learn','offset','blind','shared'):
        compare(group)

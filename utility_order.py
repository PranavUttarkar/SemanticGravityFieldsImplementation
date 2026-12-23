"""Rotate answer order after retrieval so the candidate passage cannot change."""
import json
from pathlib import Path
import numpy as np
from utility import cases,measure,Reader
from utility_policy import DOMAINS,load,outcome


def rotate(case):
    row,q,opts,y,doc = case
    return row,q,opts[1:]+opts[:1],(y-1)%len(opts),doc


def run():
    reader = Reader('small')
    for name in DOMAINS:
        reference = load('small',name)
        with Path('results/utility_rotated_'+name+'.jsonl').open('w') as f:
            for j,case in enumerate(cases(name,256)):
                assert all(case[0][k]==reference[j][k] for k in ('id','candidate','x'))
                r = measure(reader,rotate(case),j)
                print(json.dumps(r,separators=(',',':')),file=f)
        print(name,flush=True)


def association(a,b):
    joint = a*b
    return dict(corr=round(float(np.corrcoef(a,b)[0,1]),4),
                opposed=int(sum(joint<0)),same=int(sum(joint>0)),different=int(sum(a!=b)))


def report(names):
    from itertools import combinations
    for a,b in combinations(names,2):
        deltas = []
        for domain in DOMAINS:
            x,y = [load(reader,domain) for reader in [a,b]]
            assert [(r['id'],r['candidate']) for r in x]==[(r['id'],r['candidate']) for r in y]
            deltas.append([np.diff(outcome(r),axis=0)[0] for r in (x,y)])
        first,second = np.hstack(deltas)
        print(a,b,association(first,second))


if __name__=='__main__':
    import sys
    if len(sys.argv)==1:
        run()
    else:
        report(sys.argv[1:])

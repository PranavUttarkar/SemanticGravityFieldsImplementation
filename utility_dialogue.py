"""Locked follow-up. One question per dialogue, first 64 for optional reader calibration."""
import json
import numpy as np
from pathlib import Path
from scipy.stats import rankdata
from utility_policy import DOMAINS,load,inputs,metrics,outcome,MODEL,predict,audit
from utility_transfer import interval


def representation(rows):
    # Distribution alignment uses unlabeled features of the query batch.
    z = rankdata(inputs(rows),axis=0)/len(rows)-.5
    return z*3.46


def solve(x,y,ridge):
    return np.linalg.solve(x.T@x+ridge*np.eye(x.shape[1]),x.T@y)


def learned():
    data = [load('small',name) for name in ['science',*DOMAINS]]
    x = np.vstack([representation(r) for r in data])
    target = np.concatenate([np.diff(outcome(r),axis=0)[0] for r in data])
    return solve(x,target,len(x)*.3)


def compare(rows,w):
    x = representation(rows)
    main = x@w
    delta = np.diff(outcome(rows[:64]),axis=0)[0]
    updated = w+solve(x[:64],delta-main[:64],128)
    priors = json.loads(MODEL.read_text())
    methods = dict(bm=x[:,7],margin=x[:,8],relevance=predict(priors,rows,'relevance'),
                   science=predict(priors,rows),aligned=main,feedback=x@updated)
    suffix = rows[64:]
    off,on = outcome(suffix)
    print('512 evaluation examples. Correct if off / on',off.sum(),on.sum())
    print('64 calibration examples. Paired token cost',outcome(rows[:64],'tokens').sum())
    decisions = {}
    for name,scores in methods.items():
        mask = np.argsort(np.argsort(-scores[64:],kind='stable'))<256
        decisions[name] = np.where(mask,on,off)
        print(name,metrics(suffix,mask))
    return {k:interval(np.array([decisions[k]-decisions['bm']])).tolist() for k in ('science','aligned','feedback')}


if __name__=='__main__':
    weights = learned()
    for reader in ['small','base']:
        rows = load(reader,'dream')
        audit(rows,[load('small',d) for d in ['science',*DOMAINS]])
        print(reader,compare(rows,weights))

"""Compute accuracy, harm, input cost and paired uncertainty without running a reader."""
import json,sys
import numpy as np
from utility_policy import DOMAINS,load,outcome,masks,metrics,MODEL
from utility_transfer import interval


def summary(readers):
    model = json.loads(MODEL.read_text())
    report = {}
    paired = {}
    for reader in readers:
        blocks = [load(reader,d) for d in DOMAINS]
        keys = ['never','always','online','bm50','margin50','relevance50','utility50','utility75']
        report[reader] = {}
        for key in keys:
            rows = [r for group in blocks for r in group]
            mask = np.concatenate([dict(masks(model,g))[key] for g in blocks])
            res = metrics(rows,mask)
            ac = np.where(mask,*outcome(rows)[::-1])
            paired[reader,key] = ac.reshape(3,-1)
            report[reader][key] = [res['correct'],res['calls'],res['tokens'],res['wins'],res['losses']]
        print(reader,report[reader])
    for key in keys:
        mean = np.mean([report[reader][key] for reader in readers],axis=0)
        print(key,round(mean[0]*100/768,2),round(mean[2]/768,2))
    for k in ('bm50','margin50','relevance50','utility50','utility75','online'):
        gap = np.mean([paired[reader,k]-paired[reader,'always'] for reader in readers],axis=0)
        print(k,'vs always',interval(gap))
    return report


if __name__=='__main__':
    summary(sys.argv[1:])

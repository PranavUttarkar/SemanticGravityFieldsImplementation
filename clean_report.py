"""Rescore matched SGF trials from regenerated data, rejecting mismatched evidence."""
import argparse
from collections import defaultdict
import json
import numpy as np
from pathlib import Path
from tokenizers import Tokenizer

from clean import cases,digest,metric
from reference import rows
from analysis_report import paired_bootstrap


def audit(path,suite):
    tok=Tokenizer.from_file('.models/gemma/tokenizer.json')
    expected={(l,t,i):(digest(x),y) for l,t,i,x,y in cases(suite,tok)}
    archive={(r['length'],r['task'],r['index']):r['score'] for r in rows()}
    actual={}
    with path.open(encoding='utf8') as f:
        for r in map(json.loads,f):
            key=r['length'],r['task'],r['index']
            arm=r['wells']
            h,refs=expected[key]
            if (key,arm) in actual or arm not in (0,384):
                raise ValueError('Invalid or duplicate arm')
            if (r['input_sha256']!=h or r['score']!=metric(key[1],r['answer'],refs)
                    or not 0<=r['replay']<=128 or not 384<=r['recent']<512):
                raise ValueError(f'Invalid result {key}')
            actual[key,arm]=r
    if len(actual)!=2*len(expected):
        raise ValueError('Incomplete matched run')
    groups=defaultdict(list)
    paired=[]
    for key in sorted(expected):
        a,b=(actual[key,w] for w in [0,384])
        if any(a[k]!=b[k] for k in ('evidence','prompt_tokens','recent','replay')):
            raise ValueError(f'Unequal retrieval or context {key}')
        record=[100*a['score'],100*b['score'],100*(b['score']-a['score'])]
        if suite.isdigit():
            record.append(100*archive[key])
        groups[f'{key[0]}/{key[1]}'].append(record)
        paired.append(record)
    data=np.asarray(paired)
    # Unequal tiny stress strata do not support an informative interval.
    ci=None
    if suite.isdigit():
        ci=paired_bootstrap(np.asarray(list(groups.values()))).round(3).tolist()
    return dict(n=len(paired),columns=['retrieval','field','delta_pp']+(['paper'] if suite.isdigit() else []),
                means=data.mean(0).round(3).tolist(),
                wins=int(sum(data[:,2]>0)),losses=int(sum(data[:,2]<0)),
                ties=int(sum(data[:,2]==0)),
                ci95=ci,
                per_task={k:np.mean(v,axis=0).round(3).tolist() for k,v in groups.items()},
                costs=[dict(wells=w,seconds=round(sum(actual[k,w]['seconds'] for k in expected),2),
                            peak_sampled_bytes=max(actual[k,w]['bytes'] for k in expected)) for w in (0,384)])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('file',type=Path)
    p.add_argument('suite')
    args=p.parse_args()
    print(json.dumps(audit(args.file,args.suite),indent=2))

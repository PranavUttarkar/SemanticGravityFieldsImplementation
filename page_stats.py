"""Paired effects and uncertainty. Resample prompts within each task family."""
import re
import sys
import numpy as np
from statistics import mean
from audit_unified import load,inputs,MATCHED,ESSAY,json
from page_trial import normalize
from paired_stats import compare
from math import comb
from pathlib import Path


def transfer(splits):
    tasks = MATCHED+ESSAY
    scores,strict = [],[]
    for t in tasks:
        group,exact = [],[]
        for split in splits:
            arm = sorted([r for r in load(split) if r['task']==t and r['method']=='unified'],key=lambda r:r['index'])
            assert [r['index'] for r in arm]==list(range(5))
            with inputs(split,t).open(encoding='utf8') as f:
                for r,d in zip(arm,map(json.loads,f)):
                    a,y = r['answer'],d['outputs']
                    group.append(r['score'])
                    if t.startswith('qa'):
                        exact.append(normalize(a) in map(normalize,y))
                    else:
                        atoms = re.findall(r'[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*',a.lower())
                        exact.append(sorted(atoms)==sorted(v.lower() for v in y))
        print(t,round(mean(group),4),sum(exact),len(group))
        scores.append(group)
        strict.extend(exact)
    rng = np.random.default_rng(54252)
    samples = np.stack([rng.choice(s,(30000,len(s))).mean(1) for s in scores])
    print('Macro',np.mean(scores),'stratified bootstrap',np.percentile(samples.mean(0),[2.5,97.5]),'strict',mean(strict))


def costs(split):
    rows = load(split)
    compare(split)
    for m in sorted(set(r['method'] for r in rows)):
        arm = [r for r in rows if r['method']==m]
        assert len({r['setup'] for r in arm})==1
        print(split,m,len(arm),'setup+all',round(arm[0]['setup']+sum(r['total'] for r in arm),3),
              'max active',max(r['active'] for r in arm),
              {k:round(mean(r[k] for r in arm),5) for k in
               ('score','em','setup','total','disk','resident','active','peak_delta','evidence')})
        for t in ('squad','hotpot'):
            print(t,[sum(r[k] for r in arm if r['task']==t) for k in ('score','em')])


def confirmation(control=False):
    from page_trial import SECOND
    by_method = {}
    for method in (['bm25demo','examples'] if control else SECOND):
        path = Path('results',('control_' if control else 'second_')+method+'.jsonl')
        arm = list(map(json.loads,path.read_text(encoding='utf8').splitlines()))
        assert len(arm)==240 and all(r['method']==method for r in arm)
        by_method[method] = {r['question_hash']:r for r in arm}
        assert len(by_method[method])==240
        print(method,'setup+240',round(arm[0]['setup']+sum(r['total'] for r in arm),3),
              {k:round(mean(r[k] for r in arm),5) for k in
               ('support','score','em','setup','total','lookup','disk','resident','active','peak_delta','evidence')})
    pairs = [('examples','bm25demo')] if control else [('linked','bm25'),('adaptive','linked'),('examples','adaptive'),('adaptive','bm25'),('examples','bm25')]
    if control:
        prior = list(map(json.loads,Path('results/second_examples.jsonl').read_text().splitlines()))
        print('changed predictions',sum(r['answer']!=by_method['examples'][r['question_hash']]['answer'] for r in prior))
    for a,b in pairs:
        x,y = by_method[a],by_method[b]
        assert x.keys()==y.keys()
        for task in ('both','squad','hotpot'):
            for metric in ('score','em'):
                diffs = [x[k][metric]-y[k][metric] for k in x if task=='both' or x[k]['task']==task]
                w,l = diffs.count(1),diffs.count(-1)
                n = w+l
                p = min(1.,2*sum(comb(n,j) for j in range(min(w,l)+1))/2**n)
                print(a,b,task,metric,w,l,round(p,6))


if __name__=='__main__':
    splits = [s for s in sys.argv[1:] if s in ('cascade','repeat','holdout')]
    if splits:
        transfer(splits)
    for s in sys.argv[1:]:
        if s in ('second','control'):
            confirmation(s=='control')
        elif s not in splits:
            costs(s)

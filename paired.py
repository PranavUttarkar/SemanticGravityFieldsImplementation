"""Paired replay experiments, sharing the identical body KV and candidate set."""
import argparse
import copy
from dataclasses import replace
import hashlib
import json
import math
import time
import torch
from gemma import Gemma
from field import Config
from orbital import rehydrate, focus
from reference import rows, score
from run import evaluate


def pack(model, candidates, capacity):
    out = []
    for text,ctx in candidates:
        cost = len(model.ids(text))
        if 0 < cost <= capacity:
            out.append((text,ctx))
            capacity -= cost
    return out


def joint(model, cache, system, records):
    # Concatenate original token IDs without a joiner. Every arm keeps
    # exactly the same record tokens. Only the left context changes.
    if not records:
        return
    ids = [i for text,_ in records for i in model.ids(text)]
    prefix = model.ids('<|turn>user\n'+records[0][1])
    scratch = model.cache(full=True)
    model.feed(scratch,system+prefix+ids,False)
    for i in (4,9,14):
        cache[i].pool = scratch[i].exact[-len(ids):].clone()


def trials(model, sample, arms):
    def probe(model,cache,system,candidates,tail,limit):
        kept = pack(model,candidates,cache[4].cfg.recall)
        ordered = sorted(kept,key=lambda pair:sample.find(pair[0]))
        outcomes = []
        for arm in arms:
            start = time.monotonic()
            # Reads replace tensor attributes. Clone each retained tensor so
            # future changes to merging cannot couple arms.
            state = [copy.copy(f) for f in cache]
            for f in state:
                for name,v in vars(f).items():
                    if isinstance(v,torch.Tensor):
                        setattr(f,name,v.clone())
                if arm=='boost':
                    f.cfg = replace(f.cfg,replay_bias=math.log(2))
            records = kept if arm=='rank' else ordered
            if arm in ('focus','local'):
                records = focus(sample.rpartition('\n')[2],ordered)
            if arm=='local':
                # Counterfactual only. Replace part of the local ring with
                # reconstructed evidence while retaining the most recent 128.
                replay_local(model,state,system,records)
            elif arm=='joint':
                joint(model,state,system,records)
            else:
                rehydrate(model,state,system,records)
            expected = sum(len(model.ids(s)) for s,_ in records)
            if len(state[4].pool)!=expected:
                raise RuntimeError('Unequal replay budgets')
            answer = model.generate(state,tail,limit)
            outcomes.append(dict(arm=arm,answer=answer,recall_tokens=expected,
                                 offsets=[sample.find(s) for s,_ in records],
                                 replay_decode_s=round(time.monotonic()-start,3)))
        return outcomes
    return evaluate(model,sample,'sgf',Config(),128,probe=probe)


def replay_local(model, state, system, records):
    pools = [[] for _ in state]
    for s,p in records:
        ids = model.ids(s)
        scratch = model.cache(full=True)
        model.feed(scratch,system+model.ids('<|turn>user\n'+p)+ids,False)
        for i,f in enumerate(scratch):
            pools[i].append(f.exact[-len(ids):].clone())
    if not records:
        return
    for i,f in enumerate(state):
        pool = torch.cat(pools[i])
        if f.mode=='local':
            n = len(f.exact)
            if n >= 128+len(pool):
                f.exact = torch.cat((f.exact[len(pool):-128],pool,f.exact[-128:]))
        else:
            f.pool = pool


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--length',type=int,default=4096)
    p.add_argument('--tasks',nargs='+',default=['niah_multivalue','niah_multiquery'])
    p.add_argument('--arms',nargs='+',choices=['rank','order','joint','boost','focus','local'],
                   default=['rank','order','joint','boost'])
    p.add_argument('--output',default='runs/paired.jsonl')
    p.add_argument('--indices',type=int,nargs='+',default=list(range(5)))
    args=p.parse_args()
    torch.set_num_threads(6)
    model=Gemma(device='cuda' if torch.cuda.is_available() else 'cpu')
    refs={(r['task'],r['index']):r for r in rows() if r['length']==args.length}
    with open(args.output,'a',encoding='utf8') as out:
        for task in args.tasks:
            with open(f'runs/{args.length}/{task}/validation.jsonl',encoding='utf8') as file:
                for row in map(json.loads,file):
                    i=row['index']
                    if i not in args.indices:
                        continue
                    ref=refs[task,i]
                    digest=hashlib.sha256(row['input'].encode()).hexdigest()
                    if digest!=ref['input_sha256'] or row['outputs']!=ref['reference']:
                        raise ValueError('Mismatch')
                    for result in trials(model,row['input'],args.arms):
                        result.update(length=args.length,task=task,index=i,input_sha256=digest,
                                      score=score(task,result['answer'],ref['reference']))
                        print(json.dumps(result),file=out,flush=True)
                        print(task,i,result['arm'],result['score'],flush=True)

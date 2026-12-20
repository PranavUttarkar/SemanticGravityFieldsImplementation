"""Counterfactual tests. Scores here are never pooled with archived RULER."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re

from reference import rows,score


def transform(text):
    # Change all embedded values without consulting model responses or labels.
    seed=hashlib.sha256(text.encode()).hexdigest()
    rng=random.Random('counterfactual-1:'+seed)
    values={}
    def rewrite(m):
        value=m[2]
        if value not in values:
            while True:
                new=str(rng.randrange(1000000,10000000))
                if new not in text and new not in values.values():
                    values[value]=new
                    break
        return m[1]+values[value]
    changed=re.sub(r'(for [\w-]+ is: )(\d{7})\b',rewrite,text)
    if len(values)!=4:
        raise ValueError('Require four distinct source values')
    spaced=changed
    for key in re.findall(r'for ([\w-]+) is: \d{7}\b',changed):
        spaced=spaced.replace(key,key.replace('-',' '))
    return changed,spaced,values


def cases():
    originals={(r['task'],r['index']):r for r in rows() if r['length']==4096}
    for task in ('niah_multivalue','niah_multiquery'):
        with open(f'runs/4096/{task}/validation.jsonl',encoding='utf8') as f:
            for r in map(json.loads,f):
                i=r['index']
                if hashlib.sha256(r['input'].encode()).hexdigest()!=originals[task,i]['input_sha256']:
                    raise ValueError('Unexpected base prompt')
                changed,spaced,values=transform(r['input'])
                refs=[values[x] for x in originals[task,i]['reference']]
                for arm,text in [('new',changed),('spaced',spaced),('joint',spaced),('zero',spaced)]:
                    yield task,i,arm,text,refs


def run(path,subset):
    import torch
    from field import Config
    from gemma import Gemma
    from run import evaluate
    from orbital import joint,pack
    torch.set_num_threads(6)
    model=Gemma(device='cuda' if torch.cuda.is_available() else 'cpu')
    with path.open('x',encoding='utf8') as out:
        for task,i,arm,text,refs in cases():
            if subset and task!=subset:
                continue
            def probe(model,cache,system,candidates,tail,limit):
                records=pack(model,candidates,cache[4].cfg.recall)
                records.sort(key=lambda pair:text.find(pair[0]))
                joint(model,cache,system,records)
                return dict(answer=model.generate(cache,tail,limit),recall_tokens=len(cache[4].pool))
            result=evaluate(model,text,'linked',Config(wells=0 if arm=='zero' else 384),
                            128,probe=probe if arm in ('joint','zero') else None)
            row=dict(task=task,index=i,arm=arm,answer=result['answer'],recall_tokens=result['recall_tokens'],
                     input_sha256=hashlib.sha256(text.encode()).hexdigest(),score=score(task,result['answer'],refs))
            print(json.dumps(row),file=out,flush=True)
            print(task,i,arm,row['score'],flush=True)


def audit(path):
    from compare import numbers
    from statistics import mean
    expected={(t,i,a):(hashlib.sha256(x.encode()).hexdigest(),refs) for t,i,a,x,refs in cases()}
    group={}
    with path.open(encoding='utf8') as stream:
        for r in map(json.loads,stream):
            digest,refs=expected.pop((r['task'],r['index'],r['arm']))
            metric=score(r['task'],r['answer'],refs)
            if r['input_sha256']!=digest or metric!=r['score'] or r['recall_tokens']>128:
                raise ValueError('Inconsistent row')
            group.setdefault(r['arm'],[]).append((metric,numbers(r['answer'])==set(refs)))
    if expected:
        raise ValueError('Incomplete counterfactuals')
    for arm,data in group.items():
        print(arm,100*mean(s for s,e in data),sum(e for s,e in data),'exact of',len(data))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--task')
    p.add_argument('--audit',action='store_true')
    args=p.parse_args()
    if args.audit:
        audit(args.output)
    else:
        run(args.output,args.task)

"""Check replay ablations and key-value associations against regenerated inputs."""
import hashlib
import json
import re
from pathlib import Path
from statistics import mean

from compare import compare, read, numbers
from reference import rows

RESULTS=Path('results')
TASKS=('niah_multivalue','niah_multiquery')


def associations(prompt, answer, targets):
    pairs = {key:value for key,value in re.findall(
        r'for ([\w-]+) is: (\d{7})\b',prompt) if value in targets}
    if len(pairs)!=len(targets):
        raise ValueError('Expected a distinct source key for each reference number')
    # Count only explicit same-line bindings, leaving implicit lists unverified.
    seen=[]
    for line in answer.splitlines():
        names=re.findall(r'\b\w+(?:-\w+)+\b',line.casefold())
        values=numbers(line)
        if len(names)==len(values)==1:
            seen.append((names[0],next(iter(values))))
    return sorted(seen)==sorted(pairs.items()) and numbers(answer)==set(targets)


def audit(data,refs,length):
    scores={}
    for t in TASKS:
        cases=[data[t,i] for i in range(5)]
        scores[t]=round(100*mean(r['score'] for r in cases),3)
        scores[t+'_archive']=round(100*mean(refs[t,i]['score'] for i in range(5)),3)
    scores.update(compare(data,data,refs)['numeric_check']['after'])
    verified=[]
    with open(f'runs/{length}/niah_multiquery/validation.jsonl',encoding='utf8') as stream:
        for sample in map(json.loads,stream):
            key=('niah_multiquery',sample['index'])
            prompt=sample['input']
            if hashlib.sha256(prompt.encode()).hexdigest()!=refs[key]['input_sha256']:
                raise ValueError('Input mismatch')
            if associations(prompt,data[key]['answer'],refs[key]['reference']):
                verified.append(sample['index'])
    scores['all_four_bindings_verified']=verified
    return scores


def report():
    out={}
    refs={(r['task'],r['index']):r for r in rows() if r['length']==4096}
    arms={}
    for arm in ['rank','order','boost','joint','shared']:
        file='shared' if arm=='shared' else 'paired-gpu'
        data=read(RESULTS/(file+'.jsonl'),arm,4096,refs)
        if len(data)!=10:
            raise ValueError('Incomplete arm')
        arms[arm]=data
        for key,row in data.items():
            other=arms['rank'][key]
            if (sorted(row['offsets'])!=sorted(other['offsets']) or
                    row['recall_tokens']!=other['recall_tokens'] or row['recall_tokens']>128):
                raise ValueError('Unequal replay evidence')
        out[arm]=audit(data,refs,4096)
    for arm in ('order','shared'):
        out[arm+'_to_joint']=compare(arms[arm],arms['joint'],refs)
    for length,file in [(4096,'linked'),(8192,'transfer')]:
        refs={(r['task'],r['index']):r for r in rows() if r['length']==length}
        data=read(RESULTS/(file+'.jsonl'),'linked',length,refs)
        out[file]=audit({k:v for k,v in data.items() if k[0] in TASKS},refs,length)
    return out


if __name__=='__main__':
    print(json.dumps(report(),indent=2))

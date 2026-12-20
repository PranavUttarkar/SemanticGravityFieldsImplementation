"""Unconditional lexical retrieval and joint replay. No task-dependent processing."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3
import time

import torch
from field import Config
from gemma import Gemma
from orbital import joint,pack
from reference import rows,score,archive,ROOT
from run import spans


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def retrieve(model,body,offsets,cutoff):
    db=sqlite3.connect('')  # temporary on-disk database
    db.execute('CREATE VIRTUAL TABLE corpus USING fts5(text, pos UNINDEXED, context UNINDEXED)')
    context=''
    for unit,start,end in spans(body,offsets,0):
        if start>=cutoff:
            break
        if unit.strip():
            db.execute('INSERT INTO corpus VALUES(?,?,?)',(unit,start,context))
        context=(context+unit)[-160:]
    return db


def shortlist(db,question,model,budget):
    words=list(dict.fromkeys(re.findall(r'\w{2,}',question.lower())))[:64]
    if not words:
        return []
    query=' OR '.join('"'+w+'"' for w in words)
    results=db.execute('SELECT text,context,pos FROM corpus WHERE corpus MATCH ? '
                       'ORDER BY rank, pos DESC LIMIT 16',(query,))
    seen={}
    for text,ctx,pos in results:
        seen.setdefault(text,(ctx,pos))
        if len(seen)==4:
            break
    records=pack(model,[(t,c) for t,(c,p) in seen.items()],budget)
    return sorted(records,key=lambda r:seen[r[0]][1])


def novel(tok,length,index,seed=813712,hard=False):
    """Fresh natural-language records, names, placements, distractors and answers."""
    rng=random.Random(f'ledger-{seed}-{length}-{index}')
    names=[a+' '+b for a in 'Alder Cedar Moss Ash Juniper Pine Hazel Reed Elm Fir Oak Willow'.split()
           for b in 'Cove Pass Hill Bank Lake Mill Yard Gate Fort Point Ridge Grove'.split()]
    rng.shuffle(names)
    key=names.pop()
    codes=iter(rng.sample(range(1000000,10000000),12000 if hard else 6000))
    def record(name):
        return f'{name} logged shipment {next(codes)} with the evening crew.\n'
    lines=[record(rng.choice(names)) for _ in range(length//12)]
    def count(x):
        return len(tok.encode(x,add_special_tokens=False).ids)
    n=int(length*len(lines)/count(''.join(lines)))
    lines=lines[:n]
    # Three different tasks. Only the generator knows which is being evaluated.
    if index%3==0:
        refs=[str(next(codes)) for _ in range(3)]
        for p,v in zip([.07,.39,.73],refs):
            lines[int(p*n)]=f'{key} logged shipment {v} with the evening crew.\n'
        question=f'List every shipment number logged by {key}. Give numbers only.'
        task='lookup'
    elif index%3==1:
        refs=[str(next(codes))]
        old=next(codes)
        lines[int(.09*n)]=f'{key} logged shipment {old} with the evening crew.\n'
        lines[int(.68*n)]=f'Correction from {key}. The replacement shipment number is {refs[0]}.\n'
        question=f'What is the corrected shipment number for {key}? Give only the current number.'
        task='update'
    else:
        colors='amber violet crimson silver coral indigo jade ochre'.split()
        rng.shuffle(colors)
        refs=colors[:1]
        flags=[colors[0]]*18+[rng.choice(colors[1:]) for _ in range(12)]
        rng.shuffle(flags)
        if hard:
            flags=[colors[0]]*80+[colors[1]]*20
            rng.shuffle(flags)
            flags.extend([colors[1]]*6)
        for j,color in enumerate(flags):
            lines[int((j+1)*n/(len(flags)+4))]=f'Inspection {j+1} displayed the {color} flag.\n'
        question='Which flag color was displayed most frequently across inspections? Reply with one color.'
        task='aggregate'
    return task,''.join(lines)+question,refs


def cases(suite,tok):
    if suite=='deep':
        for length,indices in [(65536,[0,1,2,5]),(131072,[0,2])]:
            for i in indices:
                t,x,y=novel(tok,length,i,seed=490521,hard=True)
                yield length,t,i,x,y
    elif suite=='novel':
        for length in (16384,32768):
            for i in range(6):
                t,x,y=novel(tok,length,i)
                yield length,t,i,x,y
    else:
        length=int(suite)
        for r in rows():
            if r['length']!=length:
                continue
            t,i=r['task'],r['index']
            with open(f'runs/{length}/{t}/validation.jsonl',encoding='utf8') as f:
                sample=next(s for s in map(json.loads,f) if s['index']==i)
            if digest(sample['input'])!=r['input_sha256'] or sample['outputs']!=r['reference']:
                raise ValueError((t,i))
            yield length,t,i,sample['input'],sample['outputs']


def metric(t,answer,refs):
    if t in ('lookup','update'):
        return int(set(re.findall(r'\b\d{7}\b',answer.replace(',','')))==set(refs))
    if t=='aggregate':
        return int(answer.lower().strip(' \n.*')==refs[0])
    return score(t,answer,refs)


def infer(model,prompt,system,cfg,expand_links=False):
    body,_,question=prompt.rpartition('\n')
    encoded=model.tok.encode(body+'\n',add_special_tokens=False)
    prefix=system+model.ids('<|turn>user\n')+encoded.ids
    cache=model.cache(cfg)
    for start in range(0,len(prefix),cfg.bridge):
        model.feed(cache,prefix[start:start+cfg.bridge],False)
    recent=len(cache[4].exact)-cfg.anchor
    db=retrieve(model,body+'\n',encoded.offsets,len(encoded.ids)-recent)
    try:
        if expand_links:
            from neighborhood import expand
            records=expand(db,question,model,cfg.recall)
        else:
            records=shortlist(db,question,model,cfg.recall)
    finally:
        db.close()
    joint(model,cache,system,records)
    tail=model.ids(question+'<turn|>\n<|turn>model\n')
    result=dict(prompt_tokens=len(prefix)+len(tail),recent=recent,replay=len(cache[4].pool),
                evidence=digest(json.dumps(records)),bytes=sum(f.nbytes() for f in cache))
    result['answer']=model.generate(cache,tail,128)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('suite')
    p.add_argument('wells',type=int)
    p.add_argument('output')
    p.add_argument('--refined',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(4)
    model=Gemma(device='cuda' if torch.cuda.is_available() else 'cpu')
    with archive() as z:
        instruction=json.loads(z.read(ROOT+'system_prompts.json'))['ruler_and_deep4y']['text']
    system=model.ids('<bos><|turn>system\n'+instruction+'<turn|>\n')
    cfg=Config(wells=args.wells,matched_bridge=True,sharpen=args.refined,
               mass_bias=1. if args.refined else .5)
    with open(args.output,'x',encoding='utf8') as out:
        for length,t,i,x,y in cases(args.suite,model.tok):
            start=time.monotonic()
            row=infer(model,x,system,cfg,args.refined)
            row['refined']=args.refined
            row.update(length=length,task=t,index=i,input_sha256=digest(x),wells=args.wells,
                       score=metric(t,row['answer'],y),seconds=round(time.monotonic()-start,2))
            print(json.dumps(row),file=out,flush=True)
            print(args.wells,t,i,row['score'],row['seconds'],flush=True)

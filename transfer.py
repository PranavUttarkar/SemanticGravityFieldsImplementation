"""Paired multi-hop queries sampled after index construction, no model tuning."""
import argparse
import json
import random

import torch

from fanout import ledger, reveal
from clean import digest
from gemma import Gemma
from hybrid import Index,branch,retained
from packed import Packed,ExactPages
from reference import score
from reuse import clock,chat,feed


def links(model,n,seed):
    rng = random.Random(seed)
    lines = []
    total = 0
    while total<n:
        batch = []
        for _ in range(512):
            name,node = (f'{rng.getrandbits(48):012x}' for j in range(2))
            batch.extend([f'Archive {name} refers to depot {node}.\n',
                          f'Depot {node} uses access code {rng.randrange(100000,1000000)}.\n'])
        total += len(model.ids(''.join(batch)))
        lines.extend(batch)
    rng.shuffle(lines)
    return ''.join(lines),total


def questions(body,seed):
    rng = random.Random(seed)
    lines = body.splitlines()
    destinations = {s.split()[1]:s.split()[-1][:-1] for s in lines if s.startswith('Depot')}
    for line in rng.sample([s for s in lines if s.startswith('Archive')],8):
        words = line.split()
        yield ('What is the access code for the depot referenced by archive '+words[1]+
               '? Return only the number.',[destinations[words[-1][:-1]]])


@torch.inference_mode()
def trial(model,out,name,body,n,make_questions,seed):
    head = chat(model)
    frozen = model.cache(full=True)
    start = clock()
    feed(model,frozen,head+model.ids('Use the records below to answer the question. Return only the answer, without explanations.\n'))
    overhead = clock()-start
    methods = {}
    for cls in (Index,Packed,ExactPages):
        start = clock()
        index = cls(body)
        duration = clock()-start+overhead
        methods[cls.__name__] = (index,duration)
        if cls is Packed:
            methods['expand'] = (index,duration)
    source = digest(body)
    print('sealed',name,n,flush=True)
    for i,(q,refs) in enumerate(make_questions(body,seed)):
        order = list(methods)
        order = order[i%4:]+order[:i%4]
        for label in order:
            index,setup = methods[label]
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = clock()
            cache = branch(frozen)
            ids = index.retrieve(model,q,depth=2) if label in ('expand','ExactPages') else index.retrieve(model,q)
            read = clock()
            feed(model,cache,ids)
            answer = model.generate(cache,model.ids('\n'+q+'<turn|>\n<|turn>model\n'),48)
            end = clock()
            row = dict(task=name,actual=n,source=source,question_hash=digest(q),method=label,index=i,
                       score=score('lookup',answer,refs),answer=answer,evidence=len(ids),
                       setup=round(setup,5),read=round(read-start,5),total=round(end-start,5),
                       disk=index.disk,active=retained(cache),peak_delta=torch.cuda.max_memory_allocated()-baseline,
                       pages=getattr(index,'reads',None),seed=seed)
            print(json.dumps(row),file=out,flush=True)
            print(label,i,row['score'],flush=True)
            del cache
    for label in ('Packed','Index','ExactPages'):
        methods[label][0].close()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output')
    args = parser.parse_args()
    model = Gemma(device='cuda')
    model.generate(model.cache(full=True),chat(model),2)
    with open(args.output,'x') as out:
        for name,generate,ask,seed in [('parcel',ledger,reveal,1856301),('links',links,questions,7540121)]:
            trial(model,out,name,*generate(model,4194304,seed),ask,seed)

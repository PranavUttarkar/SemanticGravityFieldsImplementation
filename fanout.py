"""Generate questions only after all query-independent memory is frozen."""
import argparse
from adaptive import Adaptive
from recurrence import prepare_stream, recall
import json
import random
from pathlib import Path

import torch

from clean import digest
from field import Config
from gemma import Gemma
from hybrid import Index,attach,branch,distill,extra_bytes,page_cache,retained
from reference import score,rows
from reuse import chat,clock,feed
from memory_prompt import direct_head,evidence_prompt


def ledger(model,n,seed):
    rng = random.Random(seed)
    records = []
    total = 0
    while total<n:
        lines = [f'Parcel {rng.getrandbits(64):016x} was sealed by crew {rng.randrange(100000,1000000)}.\n'
                 for _ in range(1024)]
        size = len(model.ids(''.join(lines)))
        records.extend(lines)
        total += size
    while total-len(model.ids(records[-1]))>=n:
        total -= len(model.ids(records.pop()))
    return ''.join(records),total


def reveal(body,seed):
    rng = random.Random(seed+107)
    lines = body.splitlines()
    for i in range(8):
        batch = rng.sample(range(len(lines)),1+i%2)
        keys = [lines[j].split()[1] for j in batch]
        refs = [lines[j].split()[-1].rstrip('.') for j in batch]
        yield 'Which crew IDs sealed '+' and '.join(keys)+'? Reply with the crew numbers only.',refs


@torch.inference_mode()
def run(model,body,actual,reveal_fn,emit,sparse=True,limit=48,enhanced=False,adaptive=False,robust=False,
        unified=None,ablate=False,learn=False,fast=False):
    head = direct_head(model) if adaptive or unified else chat(model)
    frozen = {}
    if sparse:
        ids = model.ids(body)
        for mode in (('sink',) if sparse=='sink' else ('sink','quest')):
            start = clock()
            cache = model.cache(Config(anchor=4,window=508,wells=0),full=mode=='quest')
            if sparse=='sink':
                from streaming_graph import prefill
                prefill(model,cache,head+ids)
            else:
                feed(model,cache,head+ids)
            if mode=='quest':
                page_cache(model,cache)
            frozen[mode] = (cache,clock()-start,len(head)+len(ids))
        del ids
    start = clock()
    learned = unified and learn=='cascade' and body.count('\n\n')>64
    if learned:
        from learned_pages import LearnedPages,ROOT
        index = LearnedPages(body)
        index.disk += sum((ROOT/(s+'.npz')).stat().st_size for s in ('seed','linked'))
    elif unified:
        from unified import Unified
        index = Unified(body,learn)
    else:
        index = Adaptive(body,robust) if adaptive else Index(body,paragraphs=enhanced and body.count('\n\n')>100)
    if enhanced and not adaptive:
        index.rerank = True
        prepare_stream(index,body)
    base = model.cache(full=True)
    feed(model,base,head)
    indexed = clock()-start
    start = clock()
    memory,extra = ([],0) if unified else distill(model,head,index)
    built = clock()-start
    arms = ('spans','sample','hybrid') if enhanced and not adaptive else ('index','hybrid')
    if unified:
        arms = ('lexical','unified') if ablate else ('unified',)
        if fast:
            arms += ('fast',)
    for method in arms:
        frozen[method] = (base,indexed+(built if method=='hybrid' else 0),
                          len(head)+(extra if method=='hybrid' else 0))
    print('sealed',actual,index.n,index.disk,flush=True)
    for i,(question,refs) in enumerate(reveal_fn()):
        tail = model.ids('\n'+question+'<turn|>\n<|turn>model\n')
        methods = list(frozen)
        if fast:
            methods = methods[i%len(methods):]+methods[:i%len(methods)]
        elif i%2:
            methods.reverse()
        for method in methods:
            prefix,build,ingested = frozen[method]
            indexed_arm = method in arms
            resident = retained(prefix)
            if method=='hybrid':
                resident += sum(map(extra_bytes,memory))
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = clock()
            cache = branch(prefix)
            if learned and indexed_arm:
                from doc_memory import render
                evidence = (index.retrieve(model,question) if method=='unified'
                            else render(model,index.rank(question,True)))
                evidence = model.ids('Use the excerpts to answer the final question. Give the shortest complete answer in the original wording. Preserve names and numbers.\n')+evidence
            elif unified:
                evidence = index.retrieve(model,question,unified if method=='unified' else None,
                                          fast=method=='fast') if indexed_arm else []
            else:
                evidence = index.retrieve(model,question) if indexed_arm and (adaptive or not enhanced) else []
            if learn=='cascade' and index.small:
                evidence += model.ids('\nFollow each reference through to the end. When listing items include the starting item, all intermediate items and the last item in source order. Separate them with spaces.\n')
            if learn and indexed_arm and not learned:
                evidence = evidence_prompt(model,index.layout,evidence,learn=='compact')
            if enhanced and not adaptive:
                evidence = recall(index,model,question,method)
            feed(model,cache,evidence)
            if method=='hybrid':
                attach(cache,memory)
            ready = clock()
            token = int(model.feed(cache,tail).argmax())
            first = clock()
            output = []
            for j in range(limit):
                if token in (1,106):
                    break
                output.append(token)
                if j<limit-1:
                    token = int(model.feed(cache,[token]).argmax())
            end = clock()
            peak = torch.cuda.max_memory_allocated()-before
            answer = model.tok.decode(output)
            emit(dict(method=method,index=i,actual=actual,setup=round(build,5),ingest=ingested,
                      resident=resident,active=retained(cache),peak_delta=peak,
                      sample_bytes=getattr(index,'samples_bytes',0),disk=index.disk if indexed_arm else 0,evidence=len(evidence),
                      prepare=round(ready-start,5),ttft=round(first-start,5),total=round(end-start,5),
                      tokens=len(output),answer=answer,question_hash=digest(question),
                      score=score('lookup',answer,refs),
                      **(dict(reads=index.reads,reranked=index.reranked,layout=index.layout,
                              preview_bytes=index.bytes) if unified and indexed_arm else {})))
            del cache
    index.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output')
    parser.add_argument('--ruler',nargs='+')
    parser.add_argument('--seed',type=int,default=462813)
    parser.add_argument('--adaptive',action='store_true')
    parser.add_argument('--length',type=int,default=4194304)
    parser.add_argument('--robust',action='store_true')
    parser.add_argument('--transfer-seed',type=int)
    parser.add_argument('--variants',action='store_true')
    args = parser.parse_args()
    model = Gemma(device='cuda')
    model.generate(model.cache(full=True),chat(model),2)
    with open(args.output,'x',encoding='utf8') as out:
        def write(row):
            print(json.dumps(row),file=out,flush=True)
            print(row['method'],row['index'],row['score'],flush=True)
        if not args.ruler:
            for target in (32768,4194304):
                body,n = ledger(model,target,args.seed+target)
                sha = digest(body)
                run(model,body,n,lambda:reveal(body,args.seed+target),
                    lambda r:write(dict(r,seed=args.seed,source=sha)),target<100000)
        else:
            official = {(r['task'],r['index']):r for r in rows() if r['length']==args.length}
            if args.variants:
                with open('results/million_focus.jsonl') as f:
                    variant_hashes = {r['input_sha256'] for r in map(json.loads,f) if not r['matched'] and r['length']==args.length}
            folder = 'runs' if args.transfer_seed is None else f'runs/transfer-{args.transfer_seed}'
            for task in args.ruler:
                with Path(folder,str(args.length),task,'validation.jsonl').open(encoding='utf8') as f:
                    for item in map(json.loads,f):
                        ref = official[task,item['index']]
                        sha = digest(item['input'])
                        if args.variants:
                            assert sha in variant_hashes and sha!=ref['input_sha256']
                            ref = dict(input_sha256=sha,reference=item['outputs'],prompt_tokens=item['length'])
                        if args.transfer_seed is not None:
                            assert sha!=ref['input_sha256']
                            ref = dict(input_sha256=sha,reference=item['outputs'],prompt_tokens=item['length'])
                        assert sha == ref['input_sha256']
                        body,_,q = item['input'].rpartition('\n')
                        def report(r):
                            write(dict(r,task=task,index=item['index'],source=sha,
                                       score=score(task,r['answer'],ref['reference'])))
                        run(model,body,ref['prompt_tokens'],lambda:[(q,ref['reference'])],report,False,128,True,args.adaptive,args.robust)


if __name__=='__main__':
    main()

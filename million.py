"""Retrieve raw passages before Gemma prefill. No task labels enter selection."""
import argparse
from collections import Counter
import hashlib
import heapq
import json
import math
from pathlib import Path
import re
import subprocess
import time

from tokenizers import Tokenizer
from q8_control import request
from reference import ROOT, archive, rows, score


def collapse(body):
    # Bounded recent line dictionary. Keep one copy of recurrent boilerplate.
    seen = {}
    result = []
    for m in re.finditer(r'[^\n]+\n?', body):
        s = m[0]
        if len(s) <= 512:
            if s in seen:
                continue
            if len(seen) == 512:
                del seen[next(iter(seen))]
            seen[s] = None
        result.append(s)
    return ''.join(result)


def select(body, query, encode, method, budget=768):
    if method in ('unique','focus'):
        body = collapse(body)
    if len(body) < 2500 and len(encode(body)) <= budget:
        return encode(body)
    prefix = encode(body[:320])[:48]
    terms = sorted(set(re.findall(r'\w+', query.lower())))
    if method == 'focus':
        # Favor intact phrases appearing in few places. Keep the source lines,
        # never turn matched words into generated answers.
        lower = body.lower()
        if len(lower)==len(body):
            anchors = {}
            for term in re.findall(r'[\w-]+',query.lower()):
                if len(term)<4:
                    continue
                start = lower.find(term)
                if start<0:
                    continue
                found = []
                while start>=0 and len(found)<9:
                    found.append(start)
                    start = lower.find(term,start+1)
                if len(found)<9:
                    for p in found:
                        anchors[p] = len(term)/len(found)
            if anchors:
                result = {}
                room = budget-len(prefix)
                for p in sorted(anchors,key=anchors.get,reverse=True):
                    left = body.rfind('\n',max(0,p-160),p)+1 or max(0,p-100)
                    right = body.find('\n',p,p+300)
                    right = right if right>=0 else p+230
                    if any(a<=p<b for a,b in result):
                        continue
                    part = encode('\n'+body[left:right])[:room]
                    result[left,right] = part
                    room -= len(part)
                    if room<32:
                        break
                return prefix+[i for k in sorted(result) for i in result[k]]
    # Two passes. Only query-term document frequencies and best pages survive.
    def pages():
        for pos in range(160, len(body), 400):
            page = body[pos-80:pos+400]
            lower = page.lower()
            hits = {w:lower.count(w) for w in terms if w in lower}
            yield pos, hits
    df = Counter()
    count = 0
    for _, hits in pages():
        df.update(hits.keys())
        count += 1
    weights = {w:math.log((count+1)/(f+.5)) for w,f in df.items()}
    def rank():
        for pos, hits in pages():
            yield sum(weights[w]*v/(v+1.2) for w,v in hits.items()), pos
    best = heapq.nlargest(10, rank())
    result = {}
    room = budget-len(prefix)
    for _,pos in best:
        part = encode('\n'+body[pos-80:pos+400])[:room]
        result[pos] = part
        room -= len(part)
        if room < 32:
            break
    return prefix + [i for p in sorted(result) for i in result[p]]


def run(args):
    tok = Tokenizer.from_file('.models/gemma/tokenizer.json')
    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids
    with archive() as z:
        system = json.loads(z.read(ROOT+'system_prompts.json'))['ruler_and_deep4y']['text']
    if args.brief:
        system += ' Answer only the final question. Return just the requested answers, with no explanation or repetition of examples.'
    head = ids('<bos><|turn>system\n'+system+'<turn|>\n')+ids('<|turn>user\n')
    out = Path(args.output)
    done = set()
    if out.exists():
        for r in map(json.loads, out.read_text().splitlines()):
            done.add((r['input_sha256'],r['method'],r.get('brief',False),r.get('lean',False)))
    refs = {(r['length'],r['task'],r['index']):r for r in rows()}
    with out.open('a',encoding='utf8') as dest:
        for task in args.tasks:
            for n in args.lengths:
                path = Path(f'runs/{n}/{task}/validation.jsonl')
                if not path.exists():
                    continue
                with path.open(encoding='utf8') as f:
                    for line in f:
                        sample = json.loads(line)
                        i = sample['index']
                        ref = refs[n,task,i]
                        text = sample['input']
                        sha = hashlib.sha256(text.encode()).hexdigest()
                        matched = sha == ref['input_sha256']
                        if not matched and not args.allow_variant:
                            print('Excluded',n,task,i,flush=True)
                            continue
                        body,_,question = text.rpartition('\n')
                        for method in args.methods:
                            if (sha,method,args.brief,args.lean) in done:
                                continue
                            start = time.perf_counter()
                            tail = ids('\n'+question+'<turn|>\n<|turn>model\n')
                            room = min(768,896-len(head)-len(tail)) if args.lean else 768
                            if room<48:
                                raise ValueError('Question exceeds budget')
                            context = select(body,question,ids,method,room)
                            prompt = head+context+tail
                            retrieval = time.perf_counter()-start
                            res = request('completion',dict(prompt=prompt,n_predict=128,temperature=0,cache_prompt=False))
                            answer = res['content']
                            gold = ref['reference'] if matched else sample['outputs']
                            row = dict(length=n,task=task,index=i,method=method,input_sha256=sha,
                                       brief=args.brief, matched=matched, lean=args.lean,
                                       source_bytes=len(text.encode()),answer=answer,score=score(task,answer,gold),
                                       prompt_tokens=len(prompt),retrieval_s=retrieval,timings=res['timings'])
                            print(json.dumps(row),file=dest,flush=True)
                            print(n,task,i,method,row['score'],len(prompt),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lengths',type=int,nargs='+',default=[4194304,2097152,1048576])
    parser.add_argument('--tasks',nargs='+',default=['niah_single_1','vt','qa_1','qa_2','fwe','cwe'])
    parser.add_argument('--methods',nargs='+',choices=['unique','plain','focus'],default=['unique'])
    parser.add_argument('--brief',action='store_true')
    parser.add_argument('--lean',action='store_true')
    parser.add_argument('--allow-variant',action='store_true')
    parser.add_argument('--output',default='runs/million.jsonl')
    args = parser.parse_args()
    flags = ['-c','1024','-ub','128','-ctxcp','0','-cram','0','--no-cache-prompt'] if args.lean else ['-c','1536']
    with open(args.output+'.log','w') as log:
        proc = subprocess.Popen(['llama-server','-m','.models/gemma-q8.gguf',*flags,'-np','1','-lv','4',
            '-t','5','-ngl','0','--no-warmup','--no-webui','--host','127.0.0.1','--port','18972'],
            stdout=log,stderr=log)
        try:
            for _ in range(150):
                if proc.poll() is not None:
                    raise RuntimeError('See '+args.output+'.log')
                try:
                    if request('health').get('status')=='ok':
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError('llama-server')
            run(args)
        finally:
            proc.terminate()
            proc.wait(timeout=30)

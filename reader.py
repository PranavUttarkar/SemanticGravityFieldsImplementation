"""CPU evidence ablation. Recompute the query-independent sample before any scoring."""
import json
import argparse
from adaptive import Adaptive
from pathlib import Path
import subprocess
import time
from tokenizers import Tokenizer
from clean import digest
from hybrid import Index
from recurrence import recurrence
from q8_control import request
from reference import score,rows,archive,ROOT


class Reader:
    def __init__(self):
        self.tok = Tokenizer.from_file('.models/gemma/tokenizer.json')

    def ids(self,x):
        return self.tok.encode(x,add_special_tokens=False).ids


def evaluate(out,transfer=False):
    model = Reader()
    with archive() as z:
        system = json.loads(z.read(ROOT+'system_prompts.json'))['ruler_and_deep4y']['text']
    system += ' Answer only the final question. Return just the requested answers, with no explanation or repetition of examples.'
    head = model.ids('<bos><|turn>system\n'+system+'<turn|>\n')+model.ids('<|turn>user\n')
    refs = {(r['task'],r['index']):r for r in rows() if r['length']==4194304}
    source = 'runs/transfer-1596731' if transfer else 'runs'
    for task in ('qa_1','cwe','fwe'):
        for item in map(json.loads,open(f'{source}/4194304/{task}/validation.jsonl',encoding='utf8')):
            i = item['index']
            ref = refs[task,i]
            if transfer:
                assert digest(item['input'])!=ref['input_sha256']
                ref = dict(reference=item['outputs'],input_sha256=digest(item['input']))
            assert digest(item['input'])==ref['input_sha256']
            body,_,question = item['input'].rpartition('\n')
            start = time.perf_counter()
            if transfer:
                index = Adaptive(body)
                evidence = index.retrieve(model,question)
                index.close()
            elif max(map(len,body.splitlines()))>=65536:
                samples = recurrence(body,bits=25)
                # Preserve context, including neighboring distractors.
                text = body[:125]+'\n'+'\n'.join(s for _,s in samples)
                evidence = model.ids(text)[:1280]
            else:
                index = Index(body,paragraphs=True)
                index.rerank = True
                evidence = index.retrieve(model,question,656)
                index.close()
            prompt = head+evidence+model.ids('\n'+question+'<turn|>\n<|turn>model\n')
            prepared = time.perf_counter()-start
            result = request('completion',dict(prompt=prompt,n_predict=128,temperature=0,cache_prompt=False))
            answer = result['content']
            row = dict(task=task,index=i,source=ref['input_sha256'],answer=answer,
                       score=score(task,answer,ref['reference']),seconds=time.perf_counter()-start,
                       prepared=prepared,prompt=len(prompt))
            print(json.dumps(row),file=out,flush=True)
            print(task,i,row['score'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--transfer',action='store_true')
    opts = parser.parse_args()
    dest = 'runs/heldout' if opts.transfer else 'runs/reader'
    with open(dest+'.log','w') as log:
        proc = subprocess.Popen(['llama-server','-m','.models/gemma-q8.gguf','-c','1536','-np','1',
            '-ub','128','-ctxcp','0','-cram','0','--no-cache-prompt','-t','5','-ngl','0',
            '--no-warmup','--no-webui','--host','127.0.0.1','--port','18972'],stdout=log,stderr=log)
        try:
            for _ in range(150):
                if proc.poll() is not None:
                    raise RuntimeError('See runs/reader.log')
                try:
                    if request('health').get('status')=='ok':
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError('llama-server')
            with open(dest+'.jsonl','x') as out:
                evaluate(out,opts.transfer)
        finally:
            proc.terminate()
            proc.wait(timeout=30)

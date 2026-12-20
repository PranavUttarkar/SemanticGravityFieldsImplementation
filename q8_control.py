"""Stock llama-server full KV pilot. No customization of its attention cache."""
import json
import subprocess
import time
import urllib.request
from pathlib import Path
from tokenizers import Tokenizer
from reference import archive,ROOT,rows,score
import hashlib

def request(endpoint,body=None):
    req=urllib.request.Request('http://127.0.0.1:18972/'+endpoint,
        data=None if body is None else json.dumps(body).encode(),
        headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=900) as f:
        return json.load(f)


def main():
    tok=Tokenizer.from_file('.models/gemma/tokenizer.json')
    ids=lambda t:tok.encode(t,add_special_tokens=False).ids
    with archive() as z:
        system=json.loads(z.read(ROOT+'system_prompts.json'))['ruler_and_deep4y']['text']
    refs={(r['task'],r['index']):r for r in rows() if r['length']==8192}
    with open('runs/q8.log','w') as log:
        proc=subprocess.Popen(['llama-server','-m','.models/gemma-q8.gguf','-c','9216','-np','1',
             '-t','5','-ngl','0','--no-warmup','--no-webui','--host','127.0.0.1','--port','18972'],
             stdout=log,stderr=log)
        try:
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError('See runs/q8.log')
                try:
                    if request('health').get('status')=='ok':
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError('llama-server')
            with open('runs/q8.jsonl','x',encoding='utf8') as out:
                for t,i in [('vt',0),('niah_multiquery',1),('cwe',0)]:
                    with open(f'runs/8192/{t}/validation.jsonl',encoding='utf8') as src:
                        prompt=next(r['input'] for r in map(json.loads,src) if r['index']==i)
                    ref=refs[t,i]
                    if hashlib.sha256(prompt.encode()).hexdigest()!=ref['input_sha256']:
                        raise ValueError('hash')
                    body,_,question=prompt.rpartition('\n')
                    tokens=ids('<bos><|turn>system\n'+system+'<turn|>\n')+ids('<|turn>user\n')+ids(body+'\n')+ids(question+'<turn|>\n<|turn>model\n')
                    result=request('completion',dict(prompt=tokens,n_predict=128,temperature=0,cache_prompt=False))
                    answer=result['content']
                    row=dict(task=t,index=i,length=8192,answer=answer,input_sha256=ref['input_sha256'],
                             score=score(t,answer,ref['reference']),prompt_tokens=len(tokens),timings=result['timings'])
                    print(json.dumps(row),file=out,flush=True)
                    print(t,row['score'],flush=True)
        finally:
            proc.terminate()
            proc.wait(timeout=30)

if __name__=='__main__':
    main()

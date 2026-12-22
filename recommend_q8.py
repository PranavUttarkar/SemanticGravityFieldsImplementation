"""Local reader pilot on one memory slot. Score only, no private dialogue in outputs."""
import json,subprocess,time
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from q8_control import request
from latest import choose
from world_updates import dataset,f1


def run():
    w = np.array(json.loads(Path('weights/latest.json').read_text()))
    tok = Tokenizer.from_file('.models/gemma/tokenizer.json')
    cases = [d for d in dataset() if not d['question_id'].endswith('_abs')]
    def ask(prompt,limit):
        ids = tok.encode('<bos><|turn>user\n'+prompt+'<turn|>\n<|turn>model\n',add_special_tokens=False).ids
        res = request('completion',dict(prompt=ids,n_predict=limit,temperature=0,cache_prompt=False))
        return res['content'],len(ids)
    with open('results/world_q8.jsonl','w') as f:
        for d in cases:
            turns = [(date,' '.join(t['content'].split())) for date,s in sorted(
                     zip(d['haystack_dates'],d['haystack_sessions']),key=lambda z:z[0])
                     for t in s if t['role']=='user' and t['content'].strip()]
            q = d['question']
            picks = choose([s for _,s in turns],q,w)
            decision,n = ask('Should you look up previous conversations to answer this question? Reply SEARCH or SKIP.\n'+q,5)
            alternative,n2 = ask('You have a search tool for the user history. Personal facts may have changed. Reply SEARCH if past messages could help. Otherwise reply SKIP.\n'+q,10)
            row = dict(id=d['question_id'],gate=decision,alternative=alternative,alt_tokens=n2,search='SEARCH' in decision.upper(),gate_tokens=n)
            cache = {}
            for arm,i in [('none',-1),('bm',picks['bm']),('last',picks['last'])]:
                if i not in cache:
                    s = ' '.join(turns[i])[:750] if i>=0 else ''
                    ans,n = ask('Answer briefly using the latest relevant information. If unknown, say unknown.\nPrevious user messages:\n'+s+'\nQuestion: '+q,24)
                    cache[i] = dict(f1=f1(ans,d['answer']),tokens=n)
                row[arm] = cache[i]
            print(json.dumps(row),file=f,flush=True)
            print(row['id'],flush=True)


if __name__=='__main__':
    with open('runs/recommend.log','w') as log:
        proc = subprocess.Popen(['llama-server','-m','.models/gemma-q8.gguf','-c','2048','-np','1',
             '-t','5','-ngl','0','--no-warmup','--no-webui','--host','127.0.0.1','--port','18972'],
             stdout=log,stderr=log)
        try:
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError('See runs/recommend.log')
                try:
                    if request('health').get('status')=='ok':
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError('llama-server')
            run()
        finally:
            proc.terminate()
            proc.wait(timeout=30)

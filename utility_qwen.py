"""Cross-family forced-choice replication with stock llama.cpp."""
import subprocess,time,sys
import numpy as np
from q8_control import request
from utility_data import ROOT,fetch
from utility import LETTERS,run


def read(text,k):
    prompt = '<|im_start|>user\n'+text+'<|im_end|>\n<|im_start|>assistant\n'
    out = request('completion',dict(prompt=prompt,n_predict=1,temperature=0,cache_prompt=False,
                                    grammar='root ::= ['+LETTERS[:k]+']'))
    assert out['content'] in list(LETTERS[:k]),out['content']
    # Only correctness is available with constrained one-token generation.
    return np.eye(k)[LETTERS.index(out['content'])],out['tokens_evaluated']


if __name__=='__main__':
    file = ROOT/'reader.gguf'
    fetch('Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q8_0.gguf',file)
    with open('runs/utility_qwen.log','w') as log:
        proc = subprocess.Popen(['llama-server','-m',str(file),'-c','2048','-np','1',
              '-t','5','-ngl','0','--no-warmup','--no-webui','--host','127.0.0.1','--port','18972'],
              stdout=log,stderr=log)
        try:
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError('See runs/utility_qwen.log')
                try:
                    if request('health').get('status')=='ok':
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError('llama-server')
            read.hard_choice = True
            read('Warm up',4)
            run('qwen',read,sys.argv[1:] or ['book','reading','biomedical'])
        finally:
            proc.terminate()
            proc.wait(timeout=30)

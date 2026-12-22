"""Pinned checkout launcher. Run suite, fresh or sparse on a Kaggle GPU."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys

MATCHED = 'qa_1 qa_2 cwe fwe vt niah_single_1 niah_multikey_2 niah_multikey_3'.split()
ESSAY = 'niah_single_2 niah_single_3 niah_multikey_1 niah_multiquery niah_multivalue'.split()
N = 4194304
SEED = 1596731


def execute(*args):
    with open('setup.log','a') as log:
        try:
            subprocess.run([sys.executable,*args],check=True,stdout=log,stderr=log)
        except subprocess.CalledProcessError:
            print(Path('setup.log').read_text(errors='replace')[-1100:])
            raise


def generate(task):
    execute('generate.py','--long','--length',str(N),'--task',task,
            *(['--transfer-seed',str(SEED),'--qa-offset','2300'] if mode=='fresh' else []))
    print('generated',task,flush=True)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('suite','sparse','fresh','sink','learn')
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    execute('-m','pip','install','-q','onnxruntime','wonderwords==3.0.1')
    execute('setup_data.py',*(['--qa','--essays'] if mode in ('suite','learn') else ['--qa'] if mode=='fresh' else []))
    from unified import Ranker
    from fanout import run,ledger,reveal,chat,Gemma,score,digest,rows
    from transfer import links,questions
    from contextlib import ExitStack
    ranker = Ranker()
    model = Gemma(device='cuda')
    model.generate(model.cache(full=True),chat(model),2)
    official = {(r['task'],r['index']):r for r in rows() if r['length']==N}
    variants = {(r['task'],r['index']):r['input_sha256'] for r in
                map(json.loads,open('results/million_focus.jsonl')) if r['length']==N and not r['matched']}
    with ExitStack() as stack:
        files = {}
        def save(group,row):
            if group not in files:
                files[group] = stack.enter_context(open('/kaggle/working/'+group+'.jsonl','x'))
            print(json.dumps(row),file=files[group],flush=True)
            print(row['task'],row['index'],row['method'],row['score'],flush=True)
        if mode in ('sparse','sink'):
            for target in ([N] if mode=='sink' else [32768,N]):
                seed = SEED+target
                for task,make,ask in [('ledger',ledger,reveal),('links',links,questions)]:
                    body,n = make(model,target,seed)
                    sha = digest(body)
                    run(model,body,n,lambda:ask(body,seed),
                        lambda r:save(mode+str(target),dict(r,task=task,source=sha,seed=seed)),
                        sparse='sink' if mode=='sink' else target<N,unified=ranker)
                    if mode=='sink':
                        break
        else:
            tasks = MATCHED+ESSAY if mode!='fresh' else MATCHED[:4]
            with concurrent.futures.ThreadPoolExecutor(2) as pool:
                jobs = {task:pool.submit(generate,task) for task in tasks}
                for task,job in jobs.items():
                    job.result()
                    group = 'fresh' if mode=='fresh' else 'essay' if task in ESSAY else 'matched'
                    root = 'runs' if mode!='fresh' else f'runs/transfer-{SEED}'
                    with open(Path(root,str(N),task,'validation.jsonl'),encoding='utf8') as f:
                        for item in map(json.loads,f):
                            key = task,item['index']
                            ref = official[key]
                            sha = digest(item['input'])
                            assert (sha==ref['input_sha256']) == (group=='matched')
                            if group=='essay':
                                assert sha==variants[key]
                            labels = ref['reference'] if group=='matched' else item['outputs']
                            body,_,q = item['input'].rpartition('\n')
                            def emit(r):
                                save(group,dict(r,task=task,index=item['index'],source=sha,
                                                score=score(task,r['answer'],labels)))
                            run(model,body,item['length'],lambda:[(q,labels)],emit,
                                sparse=False,limit=128,unified=ranker,ablate=task.startswith('qa'),
                                learn=mode!='suite')

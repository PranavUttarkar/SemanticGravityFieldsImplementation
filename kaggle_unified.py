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
HOLDOUT = 98471503
CASCADE = 57134291
REPEAT = 72982153


def execute(*args):
    with open('setup.log','a') as log:
        try:
            subprocess.run([sys.executable,*args],check=True,stdout=log,stderr=log)
        except subprocess.CalledProcessError:
            print(Path('setup.log').read_text(errors='replace')[-1100:])
            raise


def generate(task):
    extra = []
    if mode in ('holdout','cascade'):
        extra = ['--transfer-seed',str(SEED),'--spread','--spread-start','5000']
    if mode in ('fresh','blind'):
        extra = ['--transfer-seed',str(SEED),'--qa-offset','2300']
        if mode=='blind':
            extra.extend(['--spread','--samples','16' if task.startswith('qa') else '8'])
    execute('generate.py','--long','--length',str(N),'--task',task,
            *extra)
    print('generated',task,flush=True)


if __name__=='__main__':
    mode, = sys.argv[1:]
    control = mode=='control'
    if control:
        mode = 'pages'
    multiscale = mode=='multiscale'
    if multiscale:
        mode = 'learn'
    repeat = mode=='repeat'
    if repeat:
        mode = 'cascade'
    assert mode in ('suite','sparse','fresh','sink','learn','blind','shared','compact','paragraph','holdout','pages','cascade','budget','natural4','second')
    if mode=='cascade':
        SEED = REPEAT if repeat else CASCADE
    if mode=='holdout':
        SEED = HOLDOUT
    if mode=='blind':
        SEED = 9042719
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    execute('-m','pip','install','-q','onnxruntime','wonderwords==3.0.1')
    data = ['--qa','--essays'] if mode in ('suite','learn','compact','holdout','cascade') else [] if mode in ('sink','sparse') else ['--qa']
    execute('setup_data.py',*data)
    from unified import Ranker
    from fanout import run,ledger,reveal,chat,Gemma,score,digest,rows
    from transfer import links,questions
    from contextlib import ExitStack
    model = Gemma(device='cuda')
    model.generate(model.cache(full=True),chat(model),2)
    if mode=='natural4':
        from sparse_pages import evaluate
        evaluate(model,large=True)
        raise SystemExit(0)
    if mode=='budget':
        from sparse_pages import evaluate
        evaluate(model)
        from page_trial import evaluate
        evaluate(model,budget=True)
        raise SystemExit(0)
    if mode in ('pages','second'):
        if mode=='second':
            from word_trial import evaluate
            evaluate(model)
        from page_trial import evaluate
        evaluate(model,second=mode=='second' or control,control=control)
        raise SystemExit(0)
    if mode=='paragraph':
        from paragraph_trial import evaluate
        evaluate(model)
        raise SystemExit(0)
    ranker = True if mode=='cascade' or multiscale else Ranker()
    if mode=='shared':
        from shared_qa import evaluate
        evaluate(model,ranker)
        raise SystemExit(0)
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
            transfer = mode in ('fresh','blind','holdout','cascade')
            tasks = MATCHED[:4] if mode in ('fresh','blind') else MATCHED+ESSAY
            with concurrent.futures.ThreadPoolExecutor(2) as pool:
                jobs = {task:pool.submit(generate,task) for task in tasks}
                for task,job in jobs.items():
                    job.result()
                    group = mode if transfer else 'essay' if task in ESSAY else 'matched'
                    if repeat:
                        group = 'repeat'
                    root = f'runs/transfer-{SEED}' if transfer else 'runs'
                    if mode=='fresh' and task.startswith('qa'):
                        root += '-qa2300'
                    with open(Path(root,str(N),task,'validation.jsonl'),encoding='utf8') as f:
                        for item in map(json.loads,f):
                            key = task,item['index']
                            ref = official.get(key,{})
                            sha = digest(item['input'])
                            assert (sha in {r['input_sha256'] for r in official.values()}) == (group=='matched')
                            if group=='matched':
                                assert sha==ref['input_sha256']
                            if group=='essay':
                                assert sha==variants[key]
                            labels = ref['reference'] if group=='matched' else item['outputs']
                            body,_,q = item['input'].rpartition('\n')
                            def emit(r):
                                save('multiscale' if multiscale else group+task if mode=='blind' else group,dict(r,task=task,index=item['index'],source=sha,
                                                score=score(task,r['answer'],labels)))
                            run(model,body,item['length'],lambda:[(q,labels)],emit,
                                sparse=False,limit=128,unified=ranker,ablate=task.startswith('qa'),
                                learn='multiscale' if multiscale else mode if mode in ('compact','cascade') else mode!='suite')

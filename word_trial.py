"""Paired post-ingest tests of two prediction-error samplers."""
import json,re,sys
from pathlib import Path
from clean import digest
from reference import score
from kaggle_unified import N
from fast_memory import sample
from timescale import read

SEED = 31968217
COUNT = 12
TASKS = ('fwe','cwe')


def source(t):
    return Path('runs',f'transfer-{SEED}',str(N),t,'validation.jsonl')


def prepare():
    from kaggle_unified import execute
    for t in TASKS:
        execute('generate.py','--long','--length',str(N),'--transfer-seed',str(SEED),
                '--samples',str(COUNT),'--task',t)


def strict(answer,refs):
    return int(sorted(re.findall('[a-z]+',answer.lower()))==sorted(w.lower() for w in refs))


def evaluate(model):
    import torch
    from hybrid import branch,retained
    from reuse import clock,feed
    from memory_prompt import direct_head
    prepare()
    with torch.inference_mode(), open('/kaggle/working/timescale.jsonl','x') as out:
        prefix = model.cache(full=True)
        feed(model,prefix,direct_head(model))
        for t in TASKS:
            for i,d in enumerate(map(json.loads,source(t).open(encoding='utf8'))):
                body,_,q = d['input'].rpartition('\n')
                arms = [('base',sample),('slow',read)]
                for name,fit in arms[::1 if i%2==0 else -1]:
                    start = clock()
                    view = body[:128]+'\n'+fit(body)
                    ids = model.ids(view)[:896]
                    setup = clock()-start
                    cache = branch(prefix)
                    start = clock()
                    feed(model,cache,ids)
                    answer = model.generate(cache,model.ids('\n'+q+'<turn|>\n<|turn>model\n'),128)
                    r = dict(total=clock()-start,task=t,index=i,source=digest(d['input']),question_hash=digest(q),
                             actual=d['length'],method=name,answer=answer,view=digest(view),setup=setup,
                             evidence=len(ids),active=retained(cache),score=score(t,answer,d['outputs']),
                             strict=strict(answer,d['outputs']))
                    print(json.dumps(r),file=out,flush=True)
                    print(t,i,name,r['score'],flush=True)


def audit(path):
    rows = list(map(json.loads,open(path,encoding='utf8')))
    data = {(r['task'],r['index'],r['method']):r for r in rows}
    assert len(rows)==len(data)==4*COUNT
    for t in TASKS:
        for i,d in enumerate(map(json.loads,source(t).open(encoding='utf8'))):
            for name in ('base','slow'):
                r = data.pop((t,i,name))
                assert r['source']==digest(d['input']) and r['actual']==d['length']
                assert r['question_hash']==digest(d['input'].rpartition('\n')[-1])
                assert r['strict']==strict(r['answer'],d['outputs'])
                assert r['score']==score(t,r['answer'],d['outputs'])
        for name in ('base','slow'):
            arm = [r for r in rows if r['task']==t and r['method']==name]
            assert len(arm)==COUNT
            print(t,name,{k:sum(r[k] for r in arm)/COUNT for k in ('score','strict','setup','total','evidence')})
    assert not data


if __name__=='__main__':
    prepare() if sys.argv[1]=='--prepare' else audit(sys.argv[1])

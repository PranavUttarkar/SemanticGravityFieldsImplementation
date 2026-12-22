"""Recreate labels independently and check complete, paired observations."""
from collections import defaultdict
from pathlib import Path
import json
import re
from statistics import mean
import sys
import subprocess
from kaggle_unified import MATCHED,ESSAY,N,HOLDOUT,CASCADE
from clean import digest
from reference import rows,score


def load(name):
    with Path('results',f'unified_{name}.jsonl').open(encoding='utf8') as f:
        return list(map(json.loads,f))


def prepare():
    """Regenerate missing inputs while preserving previous transfer offsets."""
    for split in ('learn','offset','blind','holdout','cascade'):
        for task in (MATCHED+ESSAY if split in ('learn','holdout','cascade') else MATCHED[:4]):
            extra = []
            if split in ('holdout','cascade'):
                extra = ['--transfer-seed',str(HOLDOUT if split=='holdout' else CASCADE),'--spread','--spread-start','5000']
            if split=='offset':
                extra = ['--transfer-seed','1596731','--qa-offset','2300']
            if split=='blind':
                extra = ['--transfer-seed','9042719','--spread','--samples',
                         '16' if task.startswith('qa') else '8']
            path = inputs(split,task)
            if not path.exists():
                subprocess.run([sys.executable,'generate.py','--long','--length',str(N),
                                '--task',task,*extra],check=True)
            assert path.exists(),path


def inputs(name,task):
    root = dict(offset='runs/transfer-1596731',blind='runs/transfer-9042719',holdout=f'runs/transfer-{HOLDOUT}',cascade=f'runs/transfer-{CASCADE}').get(name,'runs')
    if name=='offset' and task.startswith('qa'):
        root += '-qa2300'
    return Path(root,str(N),task,'validation.jsonl')


def verify(name):
    data = load(name)
    by_key = {(r['task'],r['index'],r['method']):r for r in data}
    assert len(data)==len(by_key)
    official = {(r['task'],r['index']):r for r in rows() if r['length']==N}
    original = name not in ('blind','offset','holdout','cascade')
    tasks = MATCHED+ESSAY if original or name in ('holdout','cascade') else MATCHED[:4]
    earlier = ['learn','offset','blind']+(['holdout'] if name=='cascade' else [])
    prior = {r['source'] for split in earlier for r in load(split)} if name in ('holdout','cascade') else set()
    old_questions = {r['question_hash'] for split in earlier for r in load(split)} if name=='cascade' else set()
    totals = defaultdict(list)
    for task in tasks:
        exact = []
        n = (16 if task.startswith('qa') else 8) if name=='blind' else 5
        with inputs(name,task).open(encoding='utf8') as f:
            for i,item in enumerate(map(json.loads,f)):
                assert item['index']==i and i<n
                sha = digest(item['input'])
                assert sha not in prior
                if task.startswith('qa'):
                    assert digest(item['input'].rpartition('\n')[-1]) not in old_questions
                matched = original and task in MATCHED
                if matched:
                    assert sha==official[task,i]['input_sha256']
                else:
                    assert sha not in {r['input_sha256'] for r in official.values()}
                labels = official[task,i]['reference'] if matched else item['outputs']
                for method in (['unified','lexical'] if task.startswith('qa') else ['unified']):
                    r = by_key.pop((task,i,method))
                    assert r['source']==sha and r['actual']==item['length'],(name,task,i)
                    assert r['question_hash']==digest(item['input'].rpartition('\n')[-1])
                    assert abs(r['score']-score(task,r['answer'],labels))<1e-7
                    totals[method,task].append(r['score'])
                    if task in ('cwe','fwe'):
                        tokens = re.findall(r'[a-zA-Z]+',r['answer'].lower())
                        exact.append(sorted(tokens)==sorted(w.lower() for w in labels))
        assert len(totals['unified',task])==n
        if exact:
            print(task,'exact lists',sum(exact),'of',n)
    assert not by_key
    print(name,len(data),{m+' '+t:round(mean(v)*100,2) for (m,t),v in totals.items()})
    for subset in [MATCHED,tasks] if original else [tasks]:
        print(len(subset),'families',round(mean(mean(totals['unified',t]) for t in subset)*100,3))
    for method in ('lexical','unified'):
        qa = [r for r in data if r['task'].startswith('qa') and r['method']==method]
        print(method,'avg QA s',round(mean(r['total'] for r in qa),3))
    return data


def sparse(name):
    from fanout import ledger,reveal
    from transfer import links,questions
    from tokenizers import Tokenizer
    class Model:
        tok = Tokenizer.from_file('.models/gemma/tokenizer.json')
        def ids(self,x):
            return self.tok.encode(x,add_special_tokens=False).ids
    data = load(name)
    groups = defaultdict(list)
    for r in data:
        groups[r['seed'],r['task']].append(r)
    assert len(groups)==(1 if name=='sink' else 4)
    for (seed,task),group in groups.items():
        target = seed-1596731
        make,ask = (ledger,reveal) if task=='ledger' else (links,questions)
        body,n = make(Model(),target,seed)
        sha = digest(body)
        qs = list(ask(body,seed))
        methods = ['sink','unified'] if name=='sink' else ['sink','quest','unified'] if target<N else ['unified']
        assert len(group)==len(methods)*8
        for method in methods:
            arm = [r for r in group if r['method']==method]
            assert sorted(r['index'] for r in arm)==list(range(8))
            strict = 0
            for r in arm:
                q,refs = qs[r['index']]
                assert r['question_hash']==digest(q) and r['source']==sha and r['actual']==n
                assert r['score']==score('lookup',r['answer'],refs)
                strict += sorted(re.findall(r'\d+',r['answer']))==sorted(refs)
            assert len({r['setup'] for r in arm})==1
            setup = arm[0]['setup']
            print(task,n,method,'strict',strict,'recall',mean(r['score'] for r in arm),
                  'setup+8',round(setup+sum(r['total'] for r in arm),3),
                  'bytes',arm[0]['resident'],arm[0]['disk'],max(r['peak_delta'] for r in arm))


if __name__=='__main__':
    if '--prepare' in sys.argv:
        prepare()
        sys.argv.remove('--prepare')
    for name in sys.argv[1:] or ('raw','offset','learn','blind','compact','holdout','sparse','sink'):
        sparse(name) if name in ('sparse','sink') else verify(name)

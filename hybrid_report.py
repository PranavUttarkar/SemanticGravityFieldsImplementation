"""Verify source and question identity, paired prediction scores and coverage."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean,median
from reference import score,rows
from clean import digest
from fanout import ledger,reveal
from reader import Reader
from transfer import links,questions


def load(name):
    return list(map(json.loads,Path('results',name+'.jsonl').read_text(encoding='utf8').splitlines()))


def verify_ledgers(name):
    reader = Reader()
    results = load(name)
    groups = defaultdict(list)
    for r in results:
        groups[r.get('task','parcel'),r['seed'],r['actual']].append(r)
    for (task,seed,n),rs in groups.items():
        target = 32768 if n<100000 else 4194304
        generate,ask = (ledger,reveal) if task=='parcel' else (links,questions)
        body,length = generate(reader,target,seed+target if name=='fanout21' else seed)
        assert n==length
        sha = digest(body)
        tests = list(ask(body,seed+target if name=='fanout21' else seed))
        if name=='fanout21':
            methods = ['index','hybrid']+(['quest','sink'] if target==32768 else [])
        else:
            methods = ['Index','Packed','expand']+(['ExactPages'] if name=='tagged26' else [])
        assert sorted((r['method'],r['index']) for r in rs)==sorted((m,i) for m in methods for i in range(8))
        for r in rs:
            q,refs = tests[r['index']]
            assert r['source']==sha and digest(q)==r['question_hash']
            assert r['score']==score('lookup',r['answer'],refs)
    assert len(results)==(64 if name=='tagged26' else 48) and len(groups)==2
    report(results)


def ruler(name,methods,n,transfer=False):
    data = load(name)
    official = {(r['task'],r['index']):r for r in rows() if r['length']==4194304}
    by_case = defaultdict(list)
    for r in data:
        by_case[r['task'],r['index']].append(r)
    assert len(by_case)==n
    for k,rs in by_case.items():
        ref = official[k]
        if transfer:
            path = Path('runs/4194304' if name=='variants27' else 'runs/transfer-1596731/4194304',k[0],'validation.jsonl')
            with path.open(encoding='utf8') as f:
                item = next(x for x in map(json.loads,f) if x['index']==k[1])
            assert digest(item['input'])!=ref['input_sha256']
            ref = dict(input_sha256=digest(item['input']),reference=item['outputs'])
        assert sorted(r.get('method','cpu') for r in rs)==sorted(methods)
        for r in rs:
            assert r['source']==ref['input_sha256']
            assert score(k[0],r['answer'],ref['reference'])==r['score']
    if not transfer:
        print('archive %.3f'% (100*mean(official[k]['score'] for k in by_case)))
    report(data)


def report(data):
    groups = defaultdict(list)
    for r in data:
        method = r.get('method','cpu')
        groups[method,r.get('task',r.get('actual'))].append(r)
        groups[method,'all'].append(r)
    for (method,key),rs in sorted(groups.items(),key=lambda x:str(x[0])):
        print(method,key,len(rs),round(mean(r['score'] for r in rs)*100,3),
              'query_s',round(sum(r.get('total',r.get('seconds')) for r in rs),3),
              'mean_disk',round(mean(r.get('disk',0) for r in rs)),
              'median_active',median(r.get('active',0) for r in rs))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('runs',nargs='+')
    for name in parser.parse_args().runs:
        print(name)
        if name in ('fanout21','transfer24','tagged26'):
            verify_ledgers(name)
        elif name in ('reader','heldout'):
            ruler(name,['cpu'],15,name=='heldout')
        elif name=='priority22':
            ruler(name,['spans','sample','hybrid'],15)
        elif name=='variants27':
            ruler(name,['index','hybrid'],25,True)
        elif name=='transfer25':
            ruler(name,['index','hybrid'],15,True)
        elif name in ('adaptive23','dual25'):
            ruler(name,['index','hybrid'],40)
        else:
            raise ValueError(name)

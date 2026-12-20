"""Validate and compare whole runs; no best-of-task selection."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean,median
import numpy as np
from tokenizers import Tokenizer
from analysis_report import paired_bootstrap
from reference import rows,score
from clean import digest,metric
from reuse import workload

ROOT=Path('results')


def read(file):
    with (ROOT/file).open(encoding='utf8') as f:
        yield from map(json.loads,f)


def main_table():
    refs={(r['task'],r['index']):r for r in rows() if r['length']==8192}
    native={(r['task'],r['index']):r for r in rows('full_kv_4k_128k') if r['length']==8192}
    arms=defaultdict(dict)
    for file in ('clean8192','refined8192','base8192','prefix'):
        for r in read(file+'.jsonl'):
            if 'wells' in r:
                name=('refined' if r.get('refined') else 'clean')+str(r['wells'])
            else:
                name=r['mode']
            key=r['task'],r['index']
            ref=refs[key]
            if r['length']!=8192 or r['input_sha256']!=ref['input_sha256'] or key in arms[name]:
                raise ValueError((file,key))
            if r['score']!=score(key[0],r['answer'],ref['reference']):
                raise ValueError('Scoring mismatch')
            arms[name][key]=r
    if set(arms)!={'clean384','clean0','refined384','refined0','full','rag','prefix'}:
        raise ValueError('Unexpected arms')
    for arm in arms.values():
        if arm.keys()!=refs.keys():
            raise ValueError('Incomplete suite')
    for k in refs:
        if native[k]['input_sha256']!=refs[k]['input_sha256']:
            raise ValueError('Archive mismatch')
        for a,b in [('clean0','rag'),('clean0','clean384'),('refined0','refined384')]:
            for field in ['recent','replay','evidence','prompt_tokens']:
                if arms[a][k][field]!=arms[b][k][field]:
                    raise ValueError((k,field))
    tasks=sorted(set(t for t,i in refs))
    def matrix(arm):
        return np.array([[100*arm[t,i]['score'] for i in range(5)] for t in tasks])
    report={}
    for name,arm in {**arms,'paper_sgf':refs,'paper_full':native}.items():
        a=matrix(arm)
        report[name]=dict(score=round(a.mean(),3),tasks=dict(zip(tasks,a.mean(1).round(3).tolist())))
        if name in arms:
            report[name].update(seconds=round(sum(r['seconds'] for r in arm.values()),3),
                                max_predecode_bytes=max(r['bytes'] for r in arm.values()),
                                mean_predecode_bytes=round(mean(r['bytes'] for r in arm.values())))
    contrasts={}
    for a,b in [('clean384','clean0'),('refined384','refined0'),('refined384','clean384'),
                ('clean384','full'),('refined384','full'),('prefix','full'),('rag','full'),
                ('prefix','rag')]:
        delta=matrix(arms[a])-matrix(arms[b])
        contrasts[a+' minus '+b]=dict(pp=round(delta.mean(),3),ci95=paired_bootstrap(delta).round(3).tolist(),
                                      wins=int((delta>0).sum()),losses=int((delta<0).sum()))
    return dict(runs=report,paired=contrasts)


def timing():
    tok=Tokenizer.from_file('.models/gemma/tokenizer.json')
    methods=['full','field','prefix','rag','tail']
    seen={}
    for r in read('bench.jsonl'):
        k=(r['length'],r['method'],r['index'])
        if k in seen:
            raise ValueError('Duplicate')
        seen[k]=r
    if len(seen)!=60:
        raise ValueError('Missing records')
    out={}
    for length in (8192,32768):
        body,questions=workload(tok,length)
        for method in methods:
            data=[seen[length,method,i] for i in range(6)]
            for i,((q,refs),r) in enumerate(zip(questions,data)):
                if (r['input_sha256']!=digest(body+q) or metric('lookup',r['answer'],refs)!=r['score']
                        or r['setup']!=data[0]['setup'] or r['resident']!=data[0]['resident']):
                    raise ValueError('Failed verification')
                if method in ('prefix','tail') and r['evidence']!=seen[length,'rag',i]['evidence']:
                    raise ValueError('Different selection')
            s=data[0]['setup']
            out[f'{length}/{method}']=dict(correct=sum(r['score'] for r in data),
                setup_s=round(s,3),cold_ttft_s=round(s+data[0]['ttft'],3),
                median_followup_ttft_ms=round(median(r['ttft'] for r in data[1:])*1000,2),
                all_s=round(s+sum(r['total'] for r in data),3),
                generated=sum(r['tokens'] for r in data),resident_bytes=data[0]['resident'],
                max_branch_bytes=max(r['active'] for r in data),sqlite_bytes=data[0]['db'])
    return out


def spread_scores():
    from spread import holdout
    tok=Tokenizer.from_file('.models/gemma/tokenizer.json')
    data={}
    for row in read('spread.jsonl'):
        key=row['method'],row['index']
        if key in data:
            raise ValueError('duplicate')
        data[key]=row
    if len(data)!=24:
        raise ValueError('incomplete')
    out={}
    for i,t,x,y in holdout(tok):
        group=['lookup','update','conflict','ordinary'][i%4]
        for method in ('recent','spread'):
            r=data[method,i]
            if r['input_sha256']!=digest(x) or r['score']!=metric(t,r['answer'],y):
                raise ValueError('holdout mismatch')
            record=out.setdefault(method,dict(correct=0,seconds=0))
            record['correct']+=r['score']
            record['seconds']+=r['seconds']
            record[group]=record.get(group,0)+r['score']
    return out


if __name__=='__main__':
    print(json.dumps(dict(**main_table(),timing=timing(),holdout=spread_scores()),indent=2))

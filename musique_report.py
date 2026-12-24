"""Paired retrieval and answer-quality summaries for the independent 4M benchmark."""
import json
from pathlib import Path
import numpy as np
from utility_transfer import interval


def rows(name):
    return [json.loads(l) for l in Path('results',name+'.jsonl').read_text().splitlines()]


def compact(name):
    p=json.loads(Path('results',name+'.json').read_text())
    records=[dict(zip(p['columns'],r,strict=True)) for r in p['rows']]
    return p['meta'],records


def summarize(data,key):
    retrieval=sum(r[key][0] for r in data)/sum(r['required'] for r in data)
    complete=sum(r[key][1] for r in data)
    return complete,round(100*retrieval,2)


def dense():
    meta,data=compact('musique_dense_compact')
    base=rows('musique_retrieval')[400:]
    assert len(data)==len(base)==400 and all(x['id']==y['id'] for x,y in zip(data,base))
    assert all(x['lexical_4']==y['linked_4'] and x['lexical_6']==y['linked_6'] for x,y in zip(data,base))
    print(meta)
    for method in ['lexical','dense','binary','asym','fusion_dense','fusion_binary','fusion_asym']:
        print(method,[summarize(data,f'{method}_{k}') for k in (4,6,64)],round(float(np.median([r[method+'_ms'] for r in data])),2))
    for k in (4,6,64):
        for a,b in [('fusion_asym','fusion_dense'),('fusion_asym','lexical'),('fusion_asym','fusion_binary')]:
            diff=np.array([r[f'{a}_{k}'][1]-r[f'{b}_{k}'][1] for r in data])
            print(k,a,b,interval(diff[None,:]))


def plans(name):
    data=rows(name)
    assert len(data)==200 and len({r['id'] for r in data})==200
    second='oracle_plan' if 'oracle' in name else 'plan'
    for arm in ['base',second]:
        print(arm,summarize(data,arm),sum(r[arm+'_em'] for r in data),
              round(100*np.mean([r[arm+'_f1'] for r in data]),3))
    diff=np.array([r[second][1]-r['base'][1] for r in data])
    print('support improvement',interval(diff[None,:]))
    diff=np.array([r[second+'_f1']-r['base_f1'] for r in data])
    print('F1 improvement',interval(diff[None,:]))


def gpu():
    _,data=compact('musique_gpu_compact')
    methods=sorted(set(r['method'] for r in data))
    cohorts={m:[r for r in data if r['method']==m] for m in methods}
    for name,group in cohorts.items():
        assert len(group)==120
        assert [r['id'] for r in group]==[r['id'] for r in cohorts[methods[0]]]
        print(name, {k:float(np.mean([r[k] for r in group])) for k in
                     ('support','recall','em','f1','input_tokens','total','lookup','active','peak_delta','disk')})
    reference=cohorts['linked']
    for name,group in cohorts.items():
        for k in ('em','f1','support'):
            diff=np.array([r[k]-s[k] for r,s in zip(group,reference)])
            print(name,k,interval(diff[None,:]))


if __name__=='__main__':
    dense()
    plans('musique_oracle')
    if Path('results/musique_plan.jsonl').exists():plans('musique_plan')
    if Path('results/musique_gpu_compact.json').exists():gpu()

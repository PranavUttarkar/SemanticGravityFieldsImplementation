"""Average paired training targets over cyclic option placements. No test-time ensemble."""
import json
from pathlib import Path
import numpy as np
from utility import cases,measure,Reader
from utility_order import rotate
from utility_policy import load,fit,predict,outcome,MODEL,DOMAINS
from utility_transfer import interval


def collect():
    reader = Reader('small')
    reference = load('small','science')
    with Path('results/utility_science_rotations.jsonl').open('w') as f:
        for i,case in enumerate(cases('science',1200)):
            assert reference[i]['id']==case[0]['id']
            assert reference[i]['x']==case[0]['x']
            labels = []
            for j in range(3):
                case = rotate(case)
                r = measure(reader,case,i+j)
                labels.append([[r[a][k] for k in ['ok','prob']] for a in ['off','on']])
            print(json.dumps(dict(id=r['id'],labels=labels)),file=f,flush=True)
            if i%250==0:
                print(i,flush=True)


def refit():
    rows = load('small','science')
    labels = list(map(json.loads,Path('results/utility_science_rotations.jsonl').read_text().splitlines()))
    assert len(rows)==len(labels)
    for r,l in zip(rows,labels):
        assert r['id']==l['id']
        for a,arm in enumerate(['off','on']):
            for k,key in enumerate(['ok','prob']):
                r[arm][key] = np.mean([r[arm][key]]+[x[a][k] for x in l['labels']])
    return fit(rows)


def evaluate(readers):
    model = refit()
    Path('weights/utility_stable.json').write_text(json.dumps(model,indent=2)+'\n')
    prior = json.loads(MODEL.read_text())
    vs = {k:[] for k in ('bm','utility','random')}
    for d in DOMAINS:
        ref = load('small',d)
        def pick(x):
            return (np.argsort(np.argsort(-np.array(x),kind='stable'))<128).astype(float)
        primary = pick(predict(model,ref))
        rankings = dict(bm=pick([r['x'][7] for r in ref]),utility=pick(predict(prior,ref)),random=.5)
        delta = np.array([np.diff(outcome(load(reader,d)),axis=0)[0] for reader in readers])
        for key,mask in rankings.items():
            vs[key].append((primary-mask)*delta.mean(0))
        print(d,'gain over random',100*((primary-.5)*delta).mean(1))
    for k,v in vs.items():
        print('rotation-trained minus',k,interval(np.array(v)))


if __name__=='__main__':
    import sys
    if len(sys.argv)==1:
        collect()
    else:
        evaluate(sys.argv[1:])

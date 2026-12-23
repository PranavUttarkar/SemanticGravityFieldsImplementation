"""Train once on science-small paired outcomes. Test without reader outputs as features."""
from pathlib import Path
import json,sys
import numpy as np

MODEL = Path('weights/utility.json')
DOMAINS = ['book','reading','biomedical']


def load(reader,name):
    path = Path('results',f'utility_{reader}_{name}.jsonl')
    if reader=='gemma':
        compact = json.loads(Path('results/utility_gemma_compact.json').read_text())
        rows = load('small',name)
        measurements = [dict(zip(compact['columns'],r)) for r in compact['domains'][name]]
        assert [r['id'] for r in rows]==[r['id'] for r in measurements]
        for row,m in zip(rows,measurements):
            row['lookup'] = m['lookup_ms']
            for arm in ('on','off'):
                row[arm] = {k:m[arm+'_'+k] for k in ('ok','tokens','ms','prob')}
    else:
        rows = list(map(json.loads,path.read_text().splitlines()))
    assert len(rows)=={'science':1200,'dream':576}.get(name,256)
    for key in ['id','source']:
        assert len({r[key] for r in rows})==len(rows)
    return rows


def inputs(rows):
    x = np.array([r['x'] for r in rows])
    # Bounded interactions to separate lexical overlap from option discrimination.
    return np.column_stack([x,x[:,0]*x[:,5],x[:,2]*x[:,5],x[:,8]*x[:,5],
                            x[:,0]*x[:,8],x[:,1]*x[:,2],x[:,3]*x[:,5]])


def outcome(rows,key='ok'):
    return np.array([[r[a][key] for r in rows] for a in ['off','on']])


def fit(rows):
    x = inputs(rows)
    center = x.mean(0)
    scale = np.maximum(.02,x.std(0))
    z = ((x-center)/scale).clip(-3,3)
    y = np.diff(outcome(rows),axis=0)[0]
    soft = np.diff(outcome(rows,'prob'),axis=0)[0]
    labels = {'utility':.5*y+.5*soft,'binary':y,'relevance':np.array([r['hit'] for r in rows])}
    result = dict(center=center.tolist(),scale=scale.tolist())
    for name,target in labels.items():
        coef = np.linalg.solve(z.T@z+len(x)*.2*np.eye(x.shape[1]),z.T@(target-target.mean()))
        offset = float(target.mean()-z.mean(0)@coef)
        result[name] = dict(coef=coef.tolist(),offset=offset)
    return result


def predict(model,rows,name='utility'):
    z = ((inputs(rows)-model['center'])/model['scale']).clip(-3,3)
    return z@model[name]['coef']+model[name]['offset']


def masks(model,rows):
    x = inputs(rows)
    u = predict(model,rows)
    n = len(rows)
    yield 'never', np.zeros(n,bool)
    yield 'always', np.ones(n,bool)
    yield 'online',u>.05
    priorities = {'bm':x[:,7],'margin':x[:,8],'cover':x[:,0],'option':x[:,5],
                  'relevance':predict(model,rows,'relevance'),
                  'binary':predict(model,rows,'binary'),'utility':u}
    for fraction in (.5,.75):
        for name,values in priorities.items():
            order = np.argsort(-values,kind='stable')
            yield name+str(int(fraction*100)),np.argsort(order)<round(n*fraction)


def metrics(rows,mask):
    off,on = outcome(rows)
    delta = on-off
    tok0,tok1 = outcome(rows,'tokens')
    ms0,ms1 = outcome(rows,'ms')
    lookup = np.array([r['lookup'] for r in rows]) if mask.any() else 0
    return dict(calls=int(mask.sum()),wins=int(sum(mask&(delta>0))),losses=int(sum(mask&(delta<0))),
                correct=int(sum(np.where(mask,on,off))),tokens=int(sum(np.where(mask,tok1,tok0))),
                ms=round(float(sum(np.where(mask,ms1,ms0)+lookup)),3))


def audit(train,sets):
    for key in ('id','source'):
        observed = set()
        for group in [train,*sets]:
            new = {r[key] for r in group}
            assert not observed&new
            observed |= new


def evaluate(model,readers):
    train = load('small','science')
    canonical = [load('small',d) for d in DOMAINS]
    audit(train,canonical)
    out = {}
    for reader in readers:
        for domain,reference in zip(DOMAINS,canonical):
            rows = load(reader,domain)
            assert all(all(r[k]==s[k] for k in ('id','candidate','source','x')) for r,s in zip(rows,reference))
            out[reader+'_'+domain] = {k:metrics(rows,m) for k,m in masks(model,rows)}
    return out


if __name__=='__main__':
    if sys.argv[1]=='fit':
        train = load('small','science')
        for k,m in masks(fit(train[:960]),train[960:]):
            print(k,metrics(train[960:],m)['correct'])
        MODEL.write_text(json.dumps(fit(train),indent=2)+'\n')
    else:
        out = evaluate(json.loads(MODEL.read_text()),sys.argv[1:])
        for key,v in out.items():
            print(key,*[v[k]['correct'] for k in v],v['online']['calls'])
        Path('results/utility_summary.json').write_text(json.dumps(out,indent=2)+'\n')

"""Matched-call ablations. Initial models are frozen. Exploratory target updates use a separate prefix."""
import json,sys
from pathlib import Path
import numpy as np
from utility_policy import load,fit,inputs,predict,outcome,DOMAINS,MODEL,metrics


def feedback(model,examples,rows):
    # Shrink a target-reader correction towards the science model.
    def embed(records):
        x = inputs(records)
        z = ((x-model['center'])/model['scale']).clip(-2,2)
        return np.column_stack([np.ones(len(records)),z])
    train = embed(examples)
    y = np.diff(outcome(examples),axis=0)[0]-predict(model,examples)
    correction = np.linalg.solve(train.T@train+128*np.eye(train.shape[1]),train.T@y)
    return predict(model,rows)+embed(rows)@correction


def ranks(rows,primary,shared,prefix):
    x = inputs(rows)
    order = dict(bm=x[:,7],margin=x[:,8],coverage=x[:,0],relevance=predict(primary,rows,'relevance'),
                 utility=predict(primary,rows),mixed=predict(shared,rows))
    if prefix:
        order['adapted'] = feedback(shared,prefix,rows)
    return order


def evaluate(rows,order):
    off,on = outcome(rows)
    delta = on-off
    saved = {}
    benefit = {}
    for name,values in order.items():
        mask = np.argsort(np.argsort(-values,kind='stable')) < len(rows)//2
        saved[name] = metrics(rows,mask)
        benefit[name] = (mask.astype(float)-.5)*delta
    return saved,benefit


def study(readers):
    primary = json.loads(MODEL.read_text())
    results = {}
    for domain in DOMAINS:
        extra = [r for d in DOMAINS if d!=domain for r in load('small',d)]
        shared = fit(load('small','science')+extra)
        candidates = [load(reader,domain) for reader in readers]
        for k in ('id','source','candidate'):
            assert not {r[k] for r in extra}&{r[k] for r in candidates[0]}
        for rows in candidates:
            assert [(r['id'],r['x']) for r in rows]==[(r['id'],r['x']) for r in candidates[0]]
        for size in (0,64):
            blocks = []
            for reader,all_rows in zip(readers,candidates):
                rows = all_rows[size:]
                order = ranks(rows,primary,shared,all_rows[:size])
                scores,effects = evaluate(rows,order)
                scores['feedback_tokens'] = int(outcome(all_rows[:size],'tokens').sum())
                scores['random_correct'] = float(outcome(rows).sum()*.5)
                results[f'{domain}_{reader}_{size}'] = scores
                blocks.append(effects)
            print(domain,'prefix',size,'points vs random')
            for name in blocks[0]:
                vals = np.array([b[name] for b in blocks])
                print(name,np.round(vals.mean(1)*100,2))
            results[f'{domain}_paired_{size}'] = {name:np.array([b[name] for b in blocks]).mean(0).tolist()
                                                 for name in blocks[0]}
    # Resample questions as clusters across readers, then give each domain equal weight.
    for size in (0,64):
        groups = [results[f'{domain}_paired_{size}'] for domain in DOMAINS]
        print('macro prefix',size)
        for key in groups[0]:
            vals = np.array([s[key] for s in groups])
            print(key,interval(vals))
        for a,b in ([('adapted','mixed')] if size else [('utility','bm'),('utility','relevance'),('mixed','utility')]):
            print(a,'minus',b,interval(np.array([np.subtract(s[a],s[b]) for s in groups])))
    Path('results/utility_transfer.json').write_text(json.dumps(results,indent=1)+'\n')


def interval(values):
    rng = np.random.default_rng(1324)
    samples = np.mean([rng.choice(v,(5000,len(v))).mean(1) for v in values],axis=0)
    return np.round(100*np.array([values.mean(),*np.quantile(samples,[.025,.975])]),3)


if __name__=='__main__':
    study(sys.argv[1:])

"""Two-hop evidence expansion with trainable candidate ranking.

Only the first development partition supplies labels. Graph traversal uses
titles and source text, with no access to question decompositions.
"""
import json,sys,time
from pathlib import Path
from contextlib import closing
from collections import defaultdict
import numpy as np
from learned_pages import LearnedPages,Evidence
from musique_trial import prepare


def search(store,q):
    e=Evidence(store,q,width=64)
    ids,x=e.expand(store.first)
    base=dict(zip(ids,store.second(x)))
    reached={i:0 for i in ids}
    parents=defaultdict(list)
    # Expand several plausible paths. Do not traverse the same node twice.
    visited=set()
    frontier=sorted(ids,key=lambda i:-base[i])[:8]
    for depth in (1,2):
        proposals={}
        for p in frontier:
            if p in visited:
                continue
            visited.add(p)
            for i,count in e.links(e.doc(p)[:1000]).items():
                if i==p:
                    continue
                if i not in reached and len(reached)>=200:
                    continue
                parents[i].append((p,depth,count))
                reached.setdefault(i,depth)
                if i not in visited:
                    proposals[i]=max(proposals.get(i,-100.),base.get(p,-4.))
        remaining=list(proposals)
        if not remaining:
            break
        logits=store.first([e.features(i) for i in remaining])
        for i,score in zip(remaining,logits):
            if i not in base:
                base[i]=float(score)-1
        frontier=sorted(remaining,key=lambda i:-(base[i]+.3*proposals[i]))[:8]
    ids=list(reached)
    first=store.first([e.features(i) for i in ids])
    rows=[]
    for i,f in zip(ids,first):
        links=parents[i]
        rows.append([*e.features(i),float(f),float(base.get(i,-8)),reached[i],
                     len(links),max([base.get(p,-8) for p,_,_ in links]+[-10]),
                     max([v for _,_,v in links]+[0])])
    return [e.doc(i) for i in ids],np.asarray(rows,dtype=np.float32)


def build():
    body,n,cases=prepare()
    with closing(LearnedPages(body)) as store,Path('runs/musique_graph.jsonl').open('w') as f:
        for j,r in enumerate(cases[:800]):
            start=time.perf_counter()
            texts,x=search(store,r['q'])
            gold=set(r['gold'])
            row=dict(id=r['id'],n=n,required=len(gold),x=x.tolist(),y=[int(t in gold) for t in texts],
                     ms=1000*(time.perf_counter()-start))
            print(json.dumps(row),file=f,flush=True)
            if j%100==0:print(j,flush=True)


def fit():
    from xgboost import XGBClassifier
    rows=[json.loads(l) for l in Path('runs/musique_graph.jsonl').read_text().splitlines()]
    assert len(rows)==800
    train,test=rows[:400],rows[400:]
    x=np.concatenate([r['x'] for r in train])
    y=np.concatenate([r['y'] for r in train])
    model=XGBClassifier(n_estimators=100,max_depth=3,learning_rate=.1,n_jobs=3,reg_lambda=3,random_state=1)
    model.fit(x,y,sample_weight=1+12*y)
    model.save_model("weights/musique_graph.json")
    old=[json.loads(l) for l in Path('results/musique_retrieval.jsonl').read_text().splitlines()][400:]
    with Path('results/musique_graph.jsonl').open('w') as f:
        for r,ref in zip(test,old,strict=True):
            assert r['id']==ref['id']
            y=np.asarray(r['y'])
            score=model.predict_proba(r['x'])[:,1]
            rank=np.argsort(-score,kind='stable')
            out=dict(id=r['id'],required=r['required'],ceiling=int(y.sum()==r['required']),candidates=len(y),ms=r['ms'])
            for b in (4,6):
                count=int(y[rank[:b]].sum())
                out[f'graph_{b}']=[count,int(count==r['required'])]
                out[f'linked_{b}']=ref[f'linked_{b}']
            print(json.dumps(out),file=f)
    report()


def report():
    rows=[json.loads(l) for l in Path('results/musique_graph.jsonl').read_text().splitlines()]
    for k in ('linked_4','graph_4','linked_6','graph_6'):
        print(k,sum(r[k][1] for r in rows),sum(r[k][0] for r in rows)/sum(r['required'] for r in rows))
    print('ceiling',sum(r['ceiling'] for r in rows),'n',len(rows),'median ms',np.median([r['ms'] for r in rows]))


if __name__=='__main__':
    if '--build' in sys.argv:build()
    fit()

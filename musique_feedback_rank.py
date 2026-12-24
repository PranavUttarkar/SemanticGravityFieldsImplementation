"""Rank all candidates visited by fixed latent relevance feedback.

The ranker observes only online scores, path information and optional
ingest-time title adjacency. Training and model selection use rows 0–399.
"""
import json,time
from pathlib import Path
from contextlib import closing
import numpy as np
from xgboost import XGBClassifier
from musique_trial import prepare
from musique_dense import load_encoder,asym_score,top
from musique_propagate import graph
from learned_pages import LearnedPages
from setup_data import download,REV


def candidates(vector,lex,bits,adjacency):
    state=vector
    selected=[]
    candidate=set(i for i,_ in lex)
    priors={i:1/(10+k) for k,(i,_) in enumerate(lex)}
    scores=[]
    ranks=[]
    for hop in range(4):
        score=asym_score(bits,state)
        rank=top(score,64)
        scores.append(score)
        ranks.append(rank)
        candidate.update(map(int,rank))
        weight=1. if hop==0 else .35
        fused={i:weight*v for i,v in priors.items()}
        for k,i in enumerate(rank):
            fused[int(i)]=fused.get(int(i),0.)+1/(10+k)
        pick=next(i for i in sorted(fused,key=lambda i:-fused[i]) if i not in selected)
        selected.append(pick)
        observed=2*np.unpackbits(bits[pick]).astype(np.float32)-1
        state=vector+.5*observed/np.sqrt(384)
        state=state/np.linalg.norm(state)
    ids=sorted(candidate)
    order={i:k for k,i in enumerate(ids)}
    rankfeat=np.zeros((len(ids),4),np.float32)
    for hop,rank in enumerate(ranks):
        for j,i in enumerate(rank):rankfeat[order[int(i)],hop]=1/(10+j)
    selection={i:1/(1+k) for k,i in enumerate(selected)}
    lexscore=dict(lex)
    x=np.column_stack([np.array([priors.get(i,0.) for i in ids]),
                     np.array([lexscore.get(i,-15.) for i in ids]),
                     np.array([selection.get(i,0.) for i in ids]),
                     rankfeat,rankfeat.max(1),rankfeat.sum(1),(rankfeat>0).sum(1),
                     *[s[ids]/np.sqrt(384) for s in scores]])
    neighbor=adjacency[np.asarray(selected),:][:,ids].toarray().T
    x_graph=np.column_stack([x,neighbor,neighbor.max(1),neighbor.sum(1)])
    for i,_ in lex:
        if i not in selected:selected.append(i)
        if len(selected)>=6:break
    return np.asarray(ids),x.astype(np.float32),x_graph.astype(np.float32),selected[:6]


def run():
    data=Path('.models/RULER/scripts/data/synthetic/json')
    download('https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json',data/'squad.json')
    download('https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json',data/'hotpotqa.json')
    download(f'https://huggingface.co/google/gemma-4-E2B-it/resolve/{REV}/tokenizer.json','.models/gemma/tokenizer.json')
    body,n,cases=prepare()
    from clean import digest
    assert digest(body)=='a01342761e8748695ca923b13e50f4c107c788344bd62fab009d485269eb96fd'
    texts=body.strip().split('\n\n')
    position={s:i for i,s in enumerate(texts)}
    begin=time.perf_counter()
    encoder=load_encoder()
    bits=np.concatenate([np.packbits(encoder(texts[j:j+64])>=0,axis=1) for j in range(0,len(texts),64)])
    encode_s=time.perf_counter()-begin
    begin=time.perf_counter()
    adjacency=graph(texts)
    graph_s=time.perf_counter()-begin
    graph_bytes=adjacency.data.nbytes+adjacency.indices.nbytes+adjacency.indptr.nbytes
    print('sealed',bits.nbytes,graph_bytes,encode_s,graph_s,flush=True)
    cache=[]
    with closing(LearnedPages(body)) as store:
        disk=store.disk
        for j,r in enumerate(cases[:800]):
            start=time.perf_counter()
            q=encoder([r['q']])[0]
            lex=[(position[s],v) for s,v in store.select(r['q']) if s in position]
            ids,x,xg,feedback=candidates(q,lex,bits,adjacency)
            ms=1000*(time.perf_counter()-start)
            gold=set(r['gold'])
            y=np.array([int(texts[i] in gold) for i in ids])
            row=dict(id=r['id'],required=len(gold),ms=ms,x=x,xg=xg,y=y,
                     lexical=[len(gold&{texts[i] for i,_ in lex[:k]}) for k in (4,6)],
                     feedback=[len(gold&{texts[i] for i in feedback[:k]}) for k in (4,6)],
                     ceiling=int(y.sum()),candidates=len(ids))
            cache.append(row)
            if j%100==0:print('collected',j,flush=True)
    fit_start=time.perf_counter()
    models={}
    for name,feature in [('learned','x'),('graph','xg')]:
        train=cache[:400]
        features=np.concatenate([r[feature] for r in train])
        labels=np.concatenate([r['y'] for r in train])
        model=XGBClassifier(n_estimators=100,max_depth=3,learning_rate=.1,n_jobs=3,reg_lambda=3,random_state=1)
        model.fit(features,labels,sample_weight=1+12*labels)
        path=Path('/kaggle/working')/('feedback_'+name+'.json')
        model.save_model(path)
        models[name]=(model,feature,path.stat().st_size)
    print('fit seconds',time.perf_counter()-fit_start,flush=True)
    with open('/kaggle/working/musique_feedback_rank.jsonl','w') as f:
        for r in cache[400:]:
            out={k:v for k,v in r.items() if k not in ('x','xg','y')}
            out.update(bits=bits.nbytes,graph_bytes=graph_bytes,lex_bytes=disk,encode_s=encode_s,graph_s=graph_s)
            for name,(model,feature,size) in models.items():
                start=time.perf_counter()
                rank=np.argsort(-model.predict_proba(r[feature])[:,1],kind='stable')
                out[name+'_ms']=r['ms']+1000*(time.perf_counter()-start)
                out[name+'_weights']=size
                out[name]=[int(r['y'][rank[:k]].sum()) for k in (4,6)]
            print(json.dumps(out),file=f,flush=True)


if __name__=='__main__':run()

"""Consolidate neighborhood semantics into compressed document addresses.

The graph is constructed during ingestion; it is discarded after diffusion.
The online scorer uses the identical 48-byte representation per record.
"""
import json,time
from pathlib import Path
from collections import defaultdict
from contextlib import closing
import numpy as np
from scipy.sparse import csr_matrix
from musique_trial import prepare
from musique_dense import load_encoder,asym_score,top
from learned_pages import LearnedPages
from doc_memory import titles,title_key
from setup_data import download,REV


def graph(texts):
    catalog=defaultdict(list)
    for i,text in enumerate(texts):
        catalog[title_key(text.partition('\n')[0])].append(i)
    a,b,w=[],[],[]
    for i,text in enumerate(texts):
        neighbors={}
        for key in set(titles(text[:1600])):
            ids=catalog.get(key,[])
            if 0<len(ids)<=12:
                for j in ids:
                    if i!=j:
                        neighbors[j]=max(neighbors.get(j,0.),1/len(ids))
        for j,value in sorted(neighbors.items()):
            a.extend([i,j])
            b.extend([j,i])
            w.extend([value,value])
    matrix=csr_matrix((np.array(w,np.float32),(a,b)),shape=(len(texts),len(texts)))
    row=np.asarray(matrix.sum(1)).ravel()
    scale=np.divide(1,np.maximum(row,1e-8))
    return matrix.multiply(scale[:,None]).tocsr()


def normalize(a):
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8)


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
    start=time.perf_counter()
    encoder=load_encoder()
    embedding=np.concatenate([encoder(texts[i:i+64]) for i in range(0,len(texts),64)])
    encode_s=time.perf_counter()-start
    start=time.perf_counter()
    adjacency=graph(texts)
    one=normalize(adjacency@embedding)
    two=normalize(adjacency@one)
    codes={'direct':np.packbits(embedding>=0,axis=1)}
    # Neighborhood mixtures occupy the same bytes as a direct embedding.
    for alpha in (.25,.5,1.):
        codes[f'one{alpha}']=np.packbits(embedding+alpha*one>=0,axis=1)
        codes[f'two{alpha}']=np.packbits(embedding+alpha*(one+two)/2>=0,axis=1)
    graph_s=time.perf_counter()-start
    edge_count=adjacency.nnz
    del embedding,one,two,adjacency
    print('sealed graph',edge_count,graph_s,encode_s,codes['direct'].nbytes,flush=True)
    rankings=list(codes)
    with closing(LearnedPages(body)) as store,open('/kaggle/working/musique_propagate.jsonl','w') as f:
        for j,r in enumerate(cases[:800]):
            q,gold=r['q'],set(r['gold'])
            start=time.perf_counter()
            query=encoder([q])[0]
            q_ms=1000*(time.perf_counter()-start)
            start=time.perf_counter()
            base=[position[s] for s,_ in store.select(q) if s in position]
            lex_ms=1000*(time.perf_counter()-start)
            out=dict(id=r['id'],actual=n,required=len(gold),bytes=codes['direct'].nbytes,
                     index_bytes=store.disk,encode_s=encode_s,graph_s=graph_s,q_ms=q_ms,lex_ms=lex_ms,edges=edge_count)
            out['lexical']=[len(gold&{texts[i] for i in base[:k]}) for k in (4,6,64)]
            for name in rankings:
                start=time.perf_counter()
                scores={int(i):1/(10+k) for k,i in enumerate(base)}
                for k,i in enumerate(top(asym_score(codes[name],query),64)):
                    scores[int(i)]=scores.get(int(i),0.)+1/(10+k)
                ordered=sorted(scores,key=lambda i:-scores[i])
                out[name]=[len(gold&{texts[i] for i in ordered[:k]}) for k in (4,6,64)]
                out[name+'_ms']=1000*(time.perf_counter()-start)+q_ms+lex_ms
            print(json.dumps(out),file=f,flush=True)
            if j%100==0:print(j,flush=True)


if __name__=='__main__':run()

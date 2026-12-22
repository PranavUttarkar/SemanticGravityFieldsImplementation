"""Compare sparse scoring on the same tokenization, top-k and compressed payload."""
import json,math,sys,time,zlib
from pathlib import Path
import numpy as np
from numba import njit
from impact import Store,WORD,code,data,score
sys.path.insert(0,'.models/bmdeps')
import bm25s


@njit(cache=True)
def accumulate(keys,ptr,ids,weights,query,n):
    scores = np.zeros(n,np.float32)
    for x in query:
        j = np.searchsorted(keys,x)
        if j<len(keys) and keys[j]==x:
            a,b = ptr[j],ptr[j+1]
            w = max(.000001,math.log((n-b+a+.5)/(b-a+.5)))
            for i in range(a,b):
                scores[ids[i]] += weights[i]*w
    return scores


def run(name,compiled=False):
    texts,ids,queries,gold = data(name)
    begin = time.perf_counter()
    store = Store(texts)
    built = time.perf_counter()
    engine = bm25s.BM25(method='lucene',k1=1.2,b=.75,backend='numpy')
    engine.index([WORD.findall(t.lower()) for t in texts],show_progress=False)
    if compiled:
        engine.activate_numba_scorer()
    stop = time.perf_counter()
    meta = dict(build=built-begin,sparse_build=stop-built,
                bytes=store.size,common=len(store.blob)+len(store.starts)*4,
                sparse_arrays=sum(a.nbytes for a in engine.scores.values() if isinstance(a,np.ndarray)))
    positions = {i:j for j,i in enumerate(ids)}
    def evaluate(q,method,qid=None):
        tokens = list(dict.fromkeys(WORD.findall(q.lower())))
        if method=='sparse':
            scores = engine.get_scores(tokens) if tokens else np.zeros(store.n)
        else:
            keys = np.array([code(t) for t in tokens],dtype=np.uint32)
            scores = accumulate(store.keys,store.ptr,store.ids,store.weights[method],keys,store.n)
        if qid in positions:
            scores[positions[qid]] = 0
        top = np.argpartition(-scores,9)[:10]
        picks = sorted((i for i in top if scores[i]>0),key=lambda i:(-scores[i],i))
        cut = time.perf_counter_ns()
        payload = [zlib.decompress(store.blob[store.starts[i]:store.starts[i+1]]).decode() for i in picks]
        return picks,cut,payload
    methods = ['sparse','blend','fixed','learned']
    start = time.perf_counter()
    for m in methods:
        evaluate('warm up',m)
    meta['warmup'] = time.perf_counter()-start
    prefix = 'compiled_' if compiled else 'speed_'
    with open('results/'+prefix+name+'.jsonl','w') as f:
        for j,(qid,g) in enumerate(gold.items()):
            r = dict(id=qid)
            if not j:
                r.update(meta)
            q = queries[qid]['text']
            for m in methods[j%4:]+methods[:j%4]:
                start = time.perf_counter_ns()
                picks,cut,payload = evaluate(q,m,qid)
                r[m+'_us'] = (time.perf_counter_ns()-start)//1000
                r[m+'_rank_us'] = (cut-start)//1000
                assert payload==[texts[i] for i in picks]
                r[m] = score([ids[i] for i in picks],g)
            f.write(json.dumps(r)+'\n')
    print(name,len(gold),flush=True)


if __name__=='__main__':
    for name in sys.argv[1:]:
        if name!='--compiled':
            run(name,'--compiled' in sys.argv)

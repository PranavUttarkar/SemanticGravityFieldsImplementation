"""Quantized semantic memory at 4M. Compare dense, binary, asymmetric and lexical fusion."""
import json,sys,time
from pathlib import Path
from contextlib import closing
import numpy as np
import torch
from musique_trial import prepare
from learned_pages import LearnedPages
from setup_data import download

REVISION='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'


def asym_score(bits,query):
    """Each byte encodes eight signs. Preserve query magnitude via lookup."""
    signs=2*np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).astype(np.float32)-1
    lut=query.reshape(-1,8)@signs.T
    out=np.zeros(len(bits),np.float32)
    # Bound the temporary score buffer independently of collection size.
    for start in range(0,len(bits),2048):
        block=bits[start:start+2048]
        out[start:start+len(block)]=lut[np.arange(bits.shape[1])[None,:],block].sum(1)
    return out


def top(scores,k):
    idx=np.argpartition(scores,-k)[-k:]
    return idx[np.argsort(-scores[idx],kind='stable')]


def load_encoder():
    from transformers import AutoTokenizer,AutoModel
    model_id='sentence-transformers/all-MiniLM-L6-v2'
    tokenizer=AutoTokenizer.from_pretrained(model_id,revision=REVISION,trust_remote_code=False)
    model=AutoModel.from_pretrained(model_id,revision=REVISION,trust_remote_code=False).cuda().eval().half()
    # Normalize in FP32, then quantize the stored representations.
    @torch.inference_mode()
    def encode(texts):
        token=tokenizer(texts,padding=True,truncation=True,max_length=256,return_tensors='pt').to('cuda')
        hidden=model(**token).last_hidden_state.float()
        mask=token['attention_mask'][...,None]
        return torch.nn.functional.normalize((hidden*mask).sum(1)/mask.sum(1),dim=1).cpu().numpy()
    return encode


def run():
    from setup_data import REV
    data=Path('.models/RULER/scripts/data/synthetic/json')
    download('https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json',data/'squad.json')
    download('https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json',data/'hotpotqa.json')
    download(f'https://huggingface.co/google/gemma-4-E2B-it/resolve/{REV}/tokenizer.json','.models/gemma/tokenizer.json')
    body,n,cases=prepare()
    from clean import digest
    assert digest(body)=='a01342761e8748695ca923b13e50f4c107c788344bd62fab009d485269eb96fd'
    encode=load_encoder()
    texts=body.strip().split('\n\n')
    position={s:i for i,s in enumerate(texts)}
    start=time.perf_counter()
    matrix=np.concatenate([encode(texts[j:j+64]) for j in range(0,len(texts),64)]).astype(np.float16)
    elapsed=time.perf_counter()-start
    start=time.perf_counter()
    bits=np.packbits(matrix>=0,axis=1)
    pack_cost=time.perf_counter()-start
    print('encoded',len(texts),matrix.nbytes,bits.nbytes,elapsed,flush=True)
    pop=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1)
    qvectors=np.concatenate([encode([r['q'] for r in cases[j:j+64]]) for j in range(400,800,64)])
    # Last batch may cross 800. The paired loop consumes only 400 entries.
    with closing(LearnedPages(body)) as store,open('/kaggle/working/musique_dense.jsonl','w') as f:
        for j,(case,q) in enumerate(zip(cases[400:800],qvectors)):
            timings={}
            candidates={}
            start=time.perf_counter()
            scores=np.einsum('ij,j->i',matrix,q.astype(np.float16),dtype=np.float32)
            candidates['dense']=top(scores,64)
            timings['dense']=time.perf_counter()-start
            start=time.perf_counter()
            binary_score=-pop[np.bitwise_xor(bits,np.packbits(q>=0))].sum(1).astype(np.float32)
            candidates['binary']=top(binary_score,64)
            timings['binary']=time.perf_counter()-start
            start=time.perf_counter()
            candidates['asym']=top(asym_score(bits,q),64)
            timings['asym']=time.perf_counter()-start
            start=time.perf_counter()
            hits=store.select(case['q'])
            candidates['lexical']=np.array([position[s] for s,_ in hits if s in position],dtype=int)
            timings['lexical']=time.perf_counter()-start
            for name in ['dense','binary','asym']:
                begin=time.perf_counter()
                # All three modes use the same reciprocal rank fusion.
                scores={}
                for arm in ['lexical',name]:
                    for rank,i in enumerate(candidates[arm]):
                        scores[int(i)]=scores.get(int(i),0.)+1/(10+rank)
                candidates['fusion_'+name]=np.array(sorted(scores,key=lambda i:-scores[i]))
                timings['fusion_'+name]=timings[name]+timings['lexical']+time.perf_counter()-begin
            gold=set(case['gold'])
            row=dict(id=case['id'],n=n,required=len(gold),index_bytes=store.disk,
                     dense_bytes=matrix.nbytes,binary_bytes=bits.nbytes,
                     encode_s=elapsed,pack_s=pack_cost,ms={k:1000*v for k,v in timings.items()})
            for name,ix in candidates.items():
                for k in [4,6,64]:
                    num=len(gold&{texts[i] for i in ix[:k]})
                    row[f'{name}_{k}']=[num,int(num==len(gold))]
            print(json.dumps(row),file=f,flush=True)
            if j%50==0:print(j,flush=True)


if __name__=='__main__':
    run()

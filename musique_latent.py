"""Learn sequential evidence acquisition without generating intermediate text.

Each update uses the query, previous state and one observed binary document
address. The retrieval budget is identical for the learned and fixed controls.
"""
import hashlib,json,random,time
from pathlib import Path
from contextlib import closing
import numpy as np
import torch
from torch import nn
from musique_trial import prepare
from musique_dense import load_encoder,asym_score,top
from musique_learned_bits import TRAIN_SHA,Address
from setup_data import download,REV
from shared_qa import clean
from learned_pages import LearnedPages


class Controller(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial=Address()
        self.transition=nn.Sequential(nn.Linear(1152,128),nn.GELU(),nn.Linear(128,384))
        nn.init.zeros_(self.transition[-1].weight)
        nn.init.zeros_(self.transition[-1].bias)

    def step(self,q,state,observed):
        return nn.functional.normalize(state+self.transition(torch.cat((q,state,observed),dim=-1)),dim=-1)


def train_rows():
    path=Path('runs/musique_train.jsonl')
    download('https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/c8f4f8c9465fb69d31a8eae894c3fd509c4ca321/musique_ans_v1.0_train.jsonl',path)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==TRAIN_SHA
    rows=[json.loads(l) for l in path.read_text(encoding='utf8').splitlines()]
    rng=random.Random(711)
    rng.shuffle(rows)
    for row in rows[:6400]:
        paragraphs={p['idx']:p for p in row['paragraphs']}
        def text(p):return clean(p['title'])+'\n'+clean(p['paragraph_text'])
        support=list(dict.fromkeys(text(paragraphs[s['paragraph_support_idx']]) for s in row['question_decomposition']
                                   if s['paragraph_support_idx'] in paragraphs))
        negatives=[text(p) for p in row['paragraphs'] if not p['is_supporting']]
        if 2<=len(support)<=4 and len(negatives)>=3:
            yield row['question'],support,rng.sample(negatives,3)


def fit(encode):
    rows=list(train_rows())
    queries=[r[0] for r in rows]
    docs=list(dict.fromkeys(t for _,p,n in rows for t in p+n))
    pos={t:i for i,t in enumerate(docs)}
    def embed(texts):
        return torch.from_numpy(np.concatenate([encode(texts[i:i+64]) for i in range(0,len(texts),64)])).cuda()
    q=embed(queries)
    d=nn.functional.normalize((2*(embed(docs)>=0).float()-1),dim=-1)
    support=torch.tensor([[pos[t] for t in p]+[-1]*(4-len(p)) for _,p,_ in rows],device='cuda')
    neg=torch.tensor([[pos[t] for t in n] for _,_,n in rows],device='cuda')
    torch.manual_seed(61)
    model=Controller().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    for epoch in range(5):
        mean=[]
        for batch in torch.randperm(len(q),device='cuda').split(64):
            current=model.initial(q[batch])
            loss=0.
            count=0
            for hop in range(4):
                valid=support[batch,hop]>=0
                if not bool(valid.any()):
                    break
                target=support[batch[valid],hop]
                candidates=torch.cat((target,neg[batch[valid]].flatten()))
                score=20*current[valid]@d[candidates].T
                labels=torch.arange(len(target),device='cuda')
                same=support[batch[valid],:,None]==candidates[None,None,:]
                mask=same.any(1)
                mask[labels,labels]=False
                score=score.masked_fill(mask,-1e4)
                loss+=nn.functional.cross_entropy(score,labels)
                count+=1
                observed=d[support[batch,hop].clamp(min=0)]
                current=model.step(q[batch],current,observed)
            opt.zero_grad()
            (loss/count).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            mean.append(float(loss.detach()/count))
        print('epoch',epoch,'mean loss',np.mean(mean),flush=True)
    model.eval()
    torch.save(model.state_dict(),'/kaggle/working/musique_latent.pt')
    return model


def retrieve(qv,lex,bits,model,mode):
    q=torch.tensor(qv[None],device='cuda')
    with torch.inference_mode():state=model.initial(q) if mode=='learned' else q
    selected=[]
    discovered=set()
    lex_prior={i:1/(10+k) for k,i in enumerate(lex)}
    for hop in range(4):
        rank=top(asym_score(bits,state[0].cpu().numpy()),64)
        discovered.update(map(int,rank))
        # Fuse ranking positions to keep lexical anchors available, with
        # diminished weight on the original query after the first read.
        weight=1.0 if hop==0 else .35
        scores={i:weight*v for i,v in lex_prior.items()}
        for k,i in enumerate(rank):
            scores[int(i)]=scores.get(int(i),0.)+1/(10+k)
        candidates=sorted(scores,key=lambda i:-scores[i])
        pick=next((i for i in candidates if i not in selected),None)
        if pick is None:break
        selected.append(pick)
        observed=2*np.unpackbits(bits[pick]).astype(np.float32)-1
        observed=torch.tensor(observed[None],device='cuda')/np.sqrt(384)
        with torch.inference_mode():
            if mode=='learned':
                state=model.step(q,state,observed)
            elif mode=='feedback':
                state=nn.functional.normalize(q+.5*observed,dim=-1)
            else:
                state=q
    for i in lex:
        if i not in selected:selected.append(i)
        if len(selected)>=6:break
    discovered.update(lex)
    return selected[:6],discovered


def run():
    data=Path('.models/RULER/scripts/data/synthetic/json')
    download('https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json',data/'squad.json')
    download('https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json',data/'hotpotqa.json')
    download(f'https://huggingface.co/google/gemma-4-E2B-it/resolve/{REV}/tokenizer.json','.models/gemma/tokenizer.json')
    body,n,cases=prepare()
    from clean import digest
    assert digest(body)=='a01342761e8748695ca923b13e50f4c107c788344bd62fab009d485269eb96fd'
    encoder=load_encoder()
    start=time.perf_counter()
    model=fit(encoder)
    fit_s=time.perf_counter()-start
    texts=body.strip().split('\n\n')
    pos={s:i for i,s in enumerate(texts)}
    start=time.perf_counter()
    bits=np.concatenate([np.packbits(encoder(texts[j:j+64])>=0,axis=1) for j in range(0,len(texts),64)])
    ingest_s=time.perf_counter()-start
    weights=sum(p.numel()*p.element_size() for p in model.parameters())
    print('sealed latent memory',bits.nbytes,weights,fit_s,ingest_s,flush=True)
    with closing(LearnedPages(body)) as store,open('/kaggle/working/musique_latent.jsonl','w') as f:
        for j,r in enumerate(cases[400:800]):
            q=r['q'];gold=set(r['gold'])
            start=time.perf_counter()
            vector=encoder([q])[0]
            lex=[pos[s] for s,_ in store.select(q) if s in pos]
            setup_ms=1000*(time.perf_counter()-start)
            out=dict(id=r['id'],required=len(gold),n=n,bits=bits.nbytes,weights=weights,
                     train_s=fit_s,ingest_s=ingest_s)
            for mode in ('static','feedback','learned'):
                start=time.perf_counter()
                selected,discovered=retrieve(vector,lex,bits,model,mode)
                out[mode+'_ms']=1000*(time.perf_counter()-start)+setup_ms
                out[mode]=[len(gold&{texts[i] for i in selected[:k]}) for k in (4,6)]
                out[mode+'_ceiling']=len(gold&{texts[i] for i in discovered})
            out['lexical']=[len(gold&{texts[i] for i in lex[:k]}) for k in (4,6)]
            print(json.dumps(out),file=f,flush=True)
            if j%50==0:print(j,flush=True)


if __name__=='__main__':run()

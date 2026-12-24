"""Learn compact semantic addresses with real multi-hop retrieval supervision."""
import json,random,re,time,hashlib
from contextlib import closing
from pathlib import Path
import numpy as np
import torch
from torch import nn
from setup_data import download,REV
from musique_trial import prepare
from musique_dense import load_encoder,asym_score,top
from learned_pages import LearnedPages
from shared_qa import clean

TRAIN_SHA='83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a'


class Address(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(384,64,bias=False),nn.GELU(),nn.Linear(64,384,bias=False))
        nn.init.zeros_(self.layers[-1].weight)

    def forward(self,x):
        return nn.functional.normalize(x+self.layers(x),dim=-1)


def training_pairs():
    file=Path('runs/musique_train.jsonl')
    download('https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/c8f4f8c9465fb69d31a8eae894c3fd509c4ca321/musique_ans_v1.0_train.jsonl',file)
    assert hashlib.sha256(file.read_bytes()).hexdigest()==TRAIN_SHA
    rows=[json.loads(l) for l in file.read_text(encoding='utf8').splitlines()]
    rng=random.Random(12817)
    rng.shuffle(rows)
    for r in rows[:6400]:
        support=[p for p in r['paragraphs'] if p['is_supporting']]
        negatives=[p for p in r['paragraphs'] if not p['is_supporting']]
        if not support or len(negatives)<2:
            continue
        q=r['question']
        chosen=rng.choice(support)
        if rng.random()<.5 and r['question_decomposition']:
            step=rng.choice(r['question_decomposition'])
            by_id={p['idx']:p for p in support}
            if step['paragraph_support_idx'] in by_id:
                chosen=by_id[step['paragraph_support_idx']]
                # Annotated intermediate entities are available only on train.
                subqs=r['question_decomposition']
                def substitute(m):
                    i=int(m.group(1))-1
                    return subqs[i]['answer'] if 0<=i<len(subqs) else m.group(0)
                q=re.sub(r'#\s*(\d+)',substitute,step['question'])
        def text(p):return clean(p['title'])+'\n'+clean(p['paragraph_text'])
        yield q, text(chosen),*[text(p) for p in rng.sample(negatives,2)]


def train(encode):
    pairs=list(training_pairs())
    queries=[p[0] for p in pairs]
    unique=list(dict.fromkeys(t for p in pairs for t in p[1:]))
    pos={t:i for i,t in enumerate(unique)}
    def embeddings(texts):
        return torch.from_numpy(np.concatenate([encode(texts[j:j+64]) for j in range(0,len(texts),64)])).cuda()
    q=embeddings(queries)
    d=embeddings(unique)
    idx=torch.tensor([[pos[t] for t in p[1:]] for p in pairs],device='cuda')
    torch.manual_seed(19)
    query,document=Address().cuda(),Address().cuda()
    opt=torch.optim.AdamW(list(query.parameters())+list(document.parameters()),lr=.002,weight_decay=.01)
    for epoch in range(4):
        order=torch.randperm(len(q),device=q.device)
        for batch in order.split(64):
            a=query(q[batch])
            b=document(d[idx[batch].flatten()])
            # Straight-through sign approximation; exact sign during the forward pass.
            soft=torch.tanh(b*12)
            sign=(2*(b>=0).float()-1)
            bits=nn.functional.normalize(soft+(sign-soft).detach(),dim=-1)
            scores=20*a@bits.T
            label=torch.arange(len(batch),device=q.device)*3
            equal=idx[batch,0,None]==idx[batch].flatten()[None,:]
            equal[torch.arange(len(batch),device=q.device),label]=False
            scores=scores.masked_fill(equal,-1e4)
            loss=nn.functional.cross_entropy(scores,label)
            loss+=.2*torch.mean((a-q[batch])**2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        print('epoch',epoch,'loss',float(loss.detach()),flush=True)
    query.eval();document.eval()
    torch.save({'query':query.state_dict(),'document':document.state_dict()},'/kaggle/working/musique_address.pt')
    return query,document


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
    query,document=train(encoder)
    train_s=time.perf_counter()-start
    texts=body.strip().split('\n\n')
    position={s:i for i,s in enumerate(texts)}
    base=[];learned=[];dense=[]
    start=time.perf_counter()
    with torch.inference_mode():
        for j in range(0,len(texts),64):
            x=encoder(texts[j:j+64])
            y=document(torch.tensor(x,device='cuda')).cpu().numpy()
            base.append(np.packbits(x>=0,axis=1))
            learned.append(np.packbits(y>=0,axis=1))
            dense.append(y.astype(np.float16))
    direct=np.concatenate(base);trained=np.concatenate(learned);full=np.concatenate(dense)
    encode_s=time.perf_counter()-start
    model_bytes=sum(p.numel()*p.element_size() for m in (query,document) for p in m.parameters())
    print('sealed learned addresses',n,model_bytes,train_s,encode_s,flush=True)
    with closing(LearnedPages(body)) as store,open('/kaggle/working/musique_learned_bits.jsonl','w') as f:
        for j,r in enumerate(cases[400:800]):
            gold=set(r['gold'])
            begin=time.perf_counter()
            x=encoder([r['q']])[0]
            encoder_ms=1000*(time.perf_counter()-begin)
            begin=time.perf_counter()
            with torch.inference_mode():y=query(torch.tensor(x[None],device='cuda'))[0].cpu().numpy()
            projection_ms=1000*(time.perf_counter()-begin)
            begin=time.perf_counter()
            lex=[position[s] for s,_ in store.select(r['q']) if s in position]
            lex_ms=1000*(time.perf_counter()-begin)
            out=dict(id=r['id'],required=len(gold),n=n,train_s=train_s,encode_s=encode_s,
                     code_bytes=trained.nbytes,full_bytes=full.nbytes,model_bytes=model_bytes)
            for arm,fn,extra in [('direct',lambda:asym_score(direct,x),0),
                                 ('trained',lambda:asym_score(trained,y),projection_ms),
                                 ('full',lambda:np.einsum('ij,j->i',full,y.astype(np.float16),dtype=np.float32),projection_ms)]:
                begin=time.perf_counter()
                candidates=top(fn(),64)
                scores={int(i):1/(10+k) for k,i in enumerate(lex)}
                for k,i in enumerate(candidates):scores[int(i)]=scores.get(int(i),0.)+1/(10+k)
                ranked=sorted(scores,key=lambda i:-scores[i])
                out[arm+'_ms']=1000*(time.perf_counter()-begin)+encoder_ms+extra+lex_ms
                out[arm]=[len(gold&{texts[i] for i in ranked[:k]}) for k in (4,6,64)]
                out[arm+'_semantic']=[len(gold&{texts[i] for i in candidates[:k]}) for k in (4,6,64)]
            print(json.dumps(out),file=f,flush=True)
            if j%50==0:print(j,flush=True)


if __name__=='__main__':run()

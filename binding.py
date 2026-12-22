"""Matched-step synthetic practice for a word-identity-free evidence scorer."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)


class Batch:
    def __init__(self,name):
        with np.load('runs/bind_'+name+'.npz') as d:
            self.__dict__.update(dict(d))
        self.lengths = np.diff(self.ends)
        self.start = self.ends[:-1]
        self.values = torch.tensor(self.x)
        self.values = self.values.sign()*self.values.abs().log1p()
        self.labels = torch.tensor(self.y,dtype=torch.float32)

    def train(self,net,steps,n,seed,offset=0):
        rng = np.random.default_rng(seed)
        assert n+offset<=len(self.ids)
        opt = torch.optim.AdamW(net.parameters(),lr=.008)
        for _ in range(steps):
            q = offset+rng.integers(n,size=16)
            ix = self.start[q,None]+np.arange(80)
            keep = ix<self.ends[q+1,None]
            k = torch.from_numpy(ix[keep])
            scores = net(self.values[k]).flatten()
            y = self.labels[k]
            loss = nn.functional.binary_cross_entropy_with_logits(scores,y,weight=1+15*y)
            opt.zero_grad()
            loss.backward()
            opt.step()

    def hits(self,scores):
        return np.array([int(self.y[a:b][np.argsort(-scores[a:b],kind='stable')[:3]].sum()==g)
                         for a,b,g in zip(self.start,self.ends[1:],self.required)])


def scramble(batch):
    # Preserve per-query labels, lexical features and the distribution of
    # neighborhood features, but reassign the latter to random candidates.
    import copy
    shuffled = copy.copy(batch)
    shuffled.values = batch.values.clone()
    rng = np.random.default_rng(93)
    for a,b in zip(batch.start,batch.ends[1:]):
        shuffled.values[a:b,37:] = batch.values[rng.permutation(b-a)+a,37:]
    return shuffled


def model(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(68,16),nn.SiLU(),nn.Linear(16,1))


def run(split):
    real,local,bridge,test = map(Batch,['real','local','bridge',split])
    assert not set(real.ids)&set(test.ids)
    assert len(set(test.ids))==len(test.ids)
    out = dict(supervised=test.teacher,ceiling=(np.add.reduceat(test.y,test.start)==test.required).astype(int))
    if split=='test':
        baseline = [json.loads(l) for l in Path('results/page_scale.jsonl').read_text().splitlines()]
        assert [r['id'] for r in baseline]==test.ids.tolist()
        out['bm25'] = np.array([r['bm25']['all'] for r in baseline])
        assert np.array_equal(out['supervised'],[r['linked']['all'] for r in baseline])
    out['anchors'] = test.hits(test.x[:,35])
    shuffled = scramble(bridge)
    for seed in range(5):
        for arm,warm in [('direct',None),('repeat',real),('local',local),('bridge',bridge),('shuffled',shuffled)]:
            net = model(seed)
            if warm:
                warm.train(net,300,64 if warm is real else 1500,seed+20,64*seed if warm is real else 0)
                if warm is not real:
                    out[f'{arm}0_{seed}'] = test.hits(net(test.values).detach().numpy().ravel())
            real.train(net,150,64,seed+40,64*seed)
            out[f'{arm}_{seed}'] = test.hits(net(test.values).detach().numpy().ravel())
        net = model(seed)
        real.train(net,300,1024,seed+20)
        real.train(net,150,1024,seed+40)
        out[f'large_{seed}'] = test.hits(net(test.values).detach().numpy().ravel())
    path = Path('results/binding_'+split+'.jsonl')
    with path.open('w') as f:
        for j,qid in enumerate(test.ids):
            row = dict(id=qid,task='hotpot' if j%2 else 'squad')
            row.update({name:int(v[j]) for name,v in out.items()})
            f.write(json.dumps(row,separators=(',',':'))+'\n')
    report(path)


def report(path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines()]
    for task in ['squad','hotpot']:
        group = [r for r in rows if r['task']==task]
        print(task,len(group))
        def scores(name):
            keys = [k for k in rows[0] if k.split('_')[0]==name]
            return np.array([[r[k] for k in keys] for r in group])
        for name in dict.fromkeys(k.split('_')[0] for k in rows[0] if k not in ('id','task')):
            m = scores(name)
            print(name,round(100*m.mean(),2),m.sum(0))
        rng = np.random.default_rng(734)
        for ref in ('repeat','local','direct','shuffled','large'):
            diff = (scores('bridge')-scores(ref)).mean(1)
            draws = rng.choice(diff,(5000,len(group))).mean(1)
            print('bridge vs',ref, np.round(100*np.quantile(draws,[.025,.975]),2))


if __name__=='__main__':
    run(sys.argv[1])

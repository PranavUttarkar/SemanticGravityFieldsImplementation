"""Export the fixed seed-zero model. Verify single-query inference and a link bonus control."""
import json
from pathlib import Path
import numpy as np


from binding_data import anchors
from learned_pages import LearnedPages, ROOT


class Core:
    def __init__(self,name='binding'):
        with np.load(ROOT/(name+'.npz'),allow_pickle=False) as w:
            self.params = [w['arr_'+str(j)] for j in range(4)]

    def __call__(self,rows):
        x = np.asarray(rows,dtype=np.float32)
        a,b,c,d = self.params
        h = (np.sign(x)*np.log1p(abs(x)))@a.T+b
        return ((h/(1+np.exp(-h)))@c.T+d).ravel()


def memory(body):
    return LearnedPages(body,models=(anchors,Core()))


def export():
    from binding import model,Batch
    net = model(0)
    Batch('bridge').train(net,300,1500,20)
    np.savez(ROOT/'binding.npz',*[p.detach().numpy() for p in net.parameters()])
    print('weight bytes',(ROOT/'binding.npz').stat().st_size)
    for name in ('dev','test'):
        batch = Batch(name)
        s = Core()(batch.x)
        np.testing.assert_allclose(s,net(batch.values).detach().numpy().ravel(),atol=1e-4)
        rows = list(map(json.loads,Path('results/binding_'+name+'.jsonl').read_text().splitlines()))
        np.testing.assert_equal(batch.hits(s),[r['bridge0_0'] for r in rows])
        # Vary the bonus for a title mention by any of the first three anchors.
        if name=='dev':
            def quality(bonus):
                return batch.hits(batch.x[:,35]+bonus*(batch.x[:,37]>0)).mean()
            best = max(np.arange(0,10.25,.25),key=quality)
            print('dev selected',best)
        rule = batch.hits(batch.x[:,35]+best*(batch.x[:,37]>0))
        print(name,rule.reshape(-1,2).mean(0))
        if name=='test':
            old = list(map(json.loads,Path('results/page_scale.jsonl').read_text().splitlines()))
            assert [r['id'] for r in old]==batch.ids.tolist()
            with open('results/binding_rules.jsonl','w') as f:
                for r,h in zip(old,rule):
                    f.write(json.dumps(dict(id=r['id'],bonus=int(h),edge=r['edge']['all']))+'\n')


if __name__=='__main__':
    export()

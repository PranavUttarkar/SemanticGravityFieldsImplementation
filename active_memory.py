"""Sequential memory maintenance under drift with an optional one-bit audit channel."""
import json,math,random,sys
from pathlib import Path
from statistics import mean
import numpy as np
from catalog import lead
from catalog_bench import read,save
from learned_pages import terms,LearnedPages,model_bytes

BLOCK = 32
RATES = np.array([.1,.9])
MODES = ('trust','local','passive','active','random','reset','fixed')


def corroborated(title,body):
    return bool({w for w in terms(title) if len(w)>=4}.intersection(terms(body)))


def environment(pairs,seed):
    """Only the simulator sees the source alignment and latent reliability."""
    rng = random.Random(seed)
    clean = True
    for start in range(0,len(pairs),BLOCK):
        batch = pairs[start:start+BLOCK]
        if rng.random()<.12:
            clean = not clean
        titles = [t for t,b in batch]
        bad = [i for i in range(len(batch)) if rng.random()<(.12 if clean else .88)]
        rng.shuffle(bad)
        for i,j in zip(bad,bad[1:]+bad[:1]):
            titles[i] = batch[j][0]
        flags = tuple(t==pair[0] for t,pair in zip(titles,batch))
        observed = [(t,b) for t,(_,b) in zip(titles,batch)]
        yield observed,flags


class Channel:
    def __init__(self,flags):
        self._flags,self.checked = flags,set()

    def ask(self,i):
        if self.checked or i<0 or i>=len(self._flags):
            raise ValueError('At most one audit per batch')
        self.checked.add(i)
        return int(self._flags[i])


class Belief:
    """Fast source belief and slow, audit-calibrated cue likelihoods."""
    def __init__(self,mode,cost=.5):
        self.mode = mode
        self.cost = cost
        self.p = .5
        self.counts = np.array([[18.,2.],[6.,14.]])
        self.random = random.Random(7314)

    def act(self,batch,channel,random_probability=0):
        return self.decide(np.array([int(corroborated(t,b)) for t,b in batch]),channel,random_probability)

    def decide(self,cue,channel,random_probability=0,consolidate=True,force=False,replay=None):
        if self.mode in ('trust','local'):
            return np.ones(len(cue),bool) if self.mode=='trust' else cue.astype(bool)
        prior = .5 if self.mode=='reset' else .1+.8*self.p
        likelihood = self.counts/self.counts.sum(1,keepdims=True)
        # Each hypothesis predicts both a visible cue and an optional audit bit.
        joint = RATES[:,None]*likelihood[1, cue]
        visible = joint+(1-RATES[:,None])*likelihood[0,cue]
        posterior = np.log([1-prior,prior])+np.log(visible).sum(1)
        self.p = 1/(1+math.exp(float(posterior[0]-posterior[1])))
        by_state = joint/visible
        def estimate(p):
            return (1-p)*by_state[0]+p*by_state[1]
        confidence = estimate(self.p)
        chosen = None
        if replay is not None:
            chosen = replay
        elif self.mode=='random' and self.random.random()<random_probability:
            chosen = self.random.randrange(len(cue))
        elif self.mode in ('active','reset','fixed'):
            # Simulate both outcomes for a representative of each cue class.
            # Value = expected reduction in incorrect keep/discard decisions.
            current = np.minimum(confidence,1-confidence).sum()
            best = -1 if force else self.cost
            for i in np.unique(cue,return_index=True)[1]:
                risk = 0.
                for a in (0,1):
                    prob = confidence[i] if a else 1-confidence[i]
                    event = by_state[1,i] if a else 1-by_state[1,i]
                    future = estimate(self.p*event/prob)
                    future[i] = a
                    risk += prob*np.minimum(future,1-future).sum()
                if current-risk>best:
                    best,chosen = current-risk,int(i)
        if chosen is not None:
            bit = channel.ask(chosen)
            prob = confidence[chosen] if bit else 1-confidence[chosen]
            event = by_state[1,chosen] if bit else 1-by_state[1,chosen]
            self.p = float(np.clip(self.p*event/prob,0.,1.))
            confidence = estimate(self.p)
            confidence[chosen] = bit
            if self.mode!='fixed' and consolidate:
                self.counts[bit,cue[chosen]] += 1
        return confidence>=.5


def simulate(pairs,seed,mode,budget=0,cost=.5):
    policy = Belief(mode,cost)
    checks = correct = aligned = 0
    docs = []
    batches = math.ceil(len(pairs)/BLOCK)
    for j,(batch,flags) in enumerate(environment(pairs,seed)):
        channel = Channel(flags)
        keep = policy.act(batch,channel,(budget-checks)/(batches-j))
        checks += len(channel.checked)
        # Diagnostics below are invisible to the policy.
        correct += sum(keep==np.asarray(flags))
        for k,(t,b) in zip(keep,batch):
            s = t+'\n'+b if k else lead(b)
            aligned += int(s==pairs[len(docs)][0]+'\n'+b)
            docs.append(s)
    if mode=='random':
        assert checks==budget
    return docs,dict(seed=seed,mode=mode,records=len(docs),audits=checks,
                     decision=correct/len(docs),alignment=aligned/len(docs))


def sweep(root):
    pairs = [(t['title'],r['text']) for t,r in zip(read(root/'clean.jsonl'),read(root/'records.jsonl'),strict=True)]
    for seed in (2314,4096,8013,9126,638):
        trace = [(np.array([int(corroborated(t,b)) for t,b in batch]),flags)
                 for batch,flags in environment(pairs,seed)]
        for cost in (.5,.25,.1,.05,.01):
            target = 0
            for mode in ('active','random','fixed','reset'):
                policy = Belief(mode,cost)
                checks = correct = 0
                for j,(cue,flags) in enumerate(trace):
                    channel = Channel(flags)
                    keep = policy.decide(cue,channel,(target-checks)/(len(trace)-j))
                    checks += len(channel.checked)
                    correct += int(np.sum(keep==np.asarray(flags)))
                if mode=='active':
                    target = checks
                if mode=='random':
                    assert checks==target
                yield dict(seed=seed,cost=cost,mode=mode,audits=checks,decision=correct/len(pairs))


def evaluate(root,cost=.5,seed_list=(2314,4096,8013,9126,638)):
    from learned_pages import Evidence,Trees
    from doc_memory import ParagraphMemory
    pairs = [(t['title'],r['text']) for t,r in zip(read(root/'clean.jsonl'),read(root/'records.jsonl'),strict=True)]
    first,second = Trees('seed'),Trees('linked')
    # Reports are produced only after a complete query-independent ingest.
    for seed in seed_list:
        budget = 0
        for mode in MODES:
            docs,row = simulate(pairs,seed,mode,budget,cost)
            row['cost'] = cost
            if mode=='active':
                budget = row['audits']
            print(seed,mode,row['audits'],round(row['decision'],4),flush=True)
            if seed==seed_list[0]:
                index = ParagraphMemory(iter(docs))
                row['bytes'] = index.disk+model_bytes()
                hits = {}
                for q in read(root/'questions.jsonl'):
                    ev = Evidence(index,q['question'])
                    ids,x = ev.expand(first)
                    logits = second(x) if x else []
                    hits[q['qid']] = [i for _,i in sorted(zip(logits,ids),reverse=True)[:3]]
                index.close()
                row['hits'] = hits
            yield row


def report(root,path):
    rows = list(read(path))
    assert len(rows)==len({(r['seed'],r['mode']) for r in rows})==35
    keys = list(read(root/'judge/keys.jsonl'))
    for m in MODES:
        arm = [r for r in rows if r['mode']==m]
        hits = next(r['hits'] for r in arm if 'hits' in r)
        assert set(hits)=={q['qid'] for q in keys}
        print(m,*[round(mean(r[k] for r in arm),5) for k in ('audits','decision','alignment')],
              [sum(set(q['support'])<=set(hits[q['qid']]) for q in keys if q['task']==t) for t in ('squad','hotpot')])


if __name__=='__main__':
    root = Path(sys.argv[1])
    if '--sweep' in sys.argv:
        path = Path('results/active_sweep.jsonl')
        if '--run' in sys.argv:
            save(path,sweep(root))
        rows = list(read(path))
        for cost in sorted({r['cost'] for r in rows},reverse=True):
            for mode in ('active','random','fixed','reset'):
                arm = [r for r in rows if r['cost']==cost and r['mode']==mode]
                print(cost,mode,mean(r['audits'] for r in arm),round(mean(r['decision'] for r in arm),5))
        raise SystemExit(0)
    low = '--low' in sys.argv
    path = Path('results/active_low.jsonl' if low else 'results/active_memory.jsonl')
    if '--run' in sys.argv:
        save(path,evaluate(root,.1,(27991,35888,17947,44813,5019)) if low else evaluate(root))
    report(root,path)

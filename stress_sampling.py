"""Diagnostic only. Check how much of a known heavy tail survives sampling.

The evaluator measures occurrence support on raw sampled words. It never
passes reference ranks or source summaries to the reader or the sampler.
"""
import json
import random
import string
from collections import Counter
from statistics import mean
import numpy as np
from fast_memory import sample
from timescale import read


def streams():
    # Power-law tails with the first rank omitted, as in RULER FWE.
    for alpha in (1.3,1.6,2.,2.4):
        for seed in range(5):
            rng = random.Random(seed+1309)
            vocab = [''.join(rng.choices(string.ascii_lowercase,k=8)) for _ in range(512)]
            assert len(set(vocab))==512
            density = np.arange(2,514,dtype=float)**(-alpha)
            words = np.repeat(np.array(vocab),np.floor(200000*density/sum(density)).astype(int))
            np.random.default_rng(seed+451).shuffle(words)
            yield alpha,seed,' '.join(words),vocab


def run():
    for alpha,seed,body,vocab in streams():
        for label,fit in [('base',sample),('slow',read)]:
            view = fit(body)
            counts = Counter(view.split())
            yield dict(alpha=alpha,seed=seed,method=label,distinct=len(counts),
                       present3=sum(v in counts for v in vocab[:3]),
                       present5=sum(v in counts for v in vocab[:5]),
                       margin=counts[vocab[2]]-max(counts[v] for v in vocab[3:]))


if __name__=='__main__':
    with open('results/stress_sampling.jsonl','x') as f:
        for r in run():
            print(json.dumps(r),file=f,flush=True)

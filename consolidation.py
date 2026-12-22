"""Separate representative calibration from targeted short-lived updates."""
import json,random,sys
from pathlib import Path
from statistics import mean
import numpy as np
from active_memory import Channel,Belief,environment,corroborated
from catalog_bench import read,save

SEEDS = (82571,11288,45197,93715,16393)
POLICIES = ('local','random','active','pooled','split')


def compare(trace,seed,budget,mode,tape=None,replay=False):
    # All methods receive exactly the same audit opportunities.
    rng = random.Random(seed+9941)
    slots = rng.sample(range(len(trace)),budget)
    random_slots = set(slots[:budget//2])
    slots = set(slots)
    belief = Belief('passive')
    checks = correct = 0
    for j,(cue,flags) in enumerate(trace):
        channel = Channel(flags)
        selected = j in slots
        random_read = mode=='random' or mode in ('pooled','split') and j in random_slots
        if mode=='local':
            keep = cue.astype(bool)
            if selected:
                i = tape[j] if replay else rng.randrange(len(cue))
                keep[i] = bool(channel.ask(i))
        else:
            belief.mode = 'passive' if not selected else 'random' if random_read else 'active'
            keep = belief.decide(cue,channel,1,consolidate=mode!='split' or random_read,force=True,
                                 replay=tape[j] if replay and selected else None)
        if tape is not None and selected:
            if replay:
                assert channel.checked=={tape[j]}
            else:
                tape[j] = next(iter(channel.checked))
        checks += len(channel.checked)
        correct += int(np.sum(keep==np.asarray(flags)))
    assert checks==budget
    return dict(seed=seed,budget=budget,mode=mode,accuracy=correct/sum(len(x) for x,_ in trace))


def run(root,replay=False):
    pairs = [(t['title'],r['text']) for t,r in zip(read(root/'clean.jsonl'),read(root/'records.jsonl'),strict=True)]
    for seed in SEEDS:
        trace = [(np.array([int(corroborated(t,b)) for t,b in batch]),flags)
                 for batch,flags in environment(pairs,seed)]
        for budget in (128,512,960):
            if replay:
                tape = {}
                yield compare(trace,seed,budget,'split',tape)
                for mode in ('pooled','local'):
                    yield compare(trace,seed,budget,mode,tape,True)
            else:
                for mode in POLICIES:
                    yield compare(trace,seed,budget,mode)


if __name__=='__main__':
    replay = '--replay' in sys.argv
    methods = ('pooled','split','local') if replay else POLICIES
    path = Path('results/consolidation_replay.jsonl' if replay else 'results/consolidation.jsonl')
    if '--run' in sys.argv:
        save(path,run(Path(sys.argv[1]),replay))
    rows = list(read(path))
    assert len(rows)==len({(r['seed'],r['mode'],r['budget']) for r in rows})==15*len(methods)
    for budget in (128,512,960):
        print(budget,{mode:round(mean(r['accuracy'] for r in rows if r['mode']==mode and r['budget']==budget),5)
                      for mode in methods})

"""Evidence retention only. Vary locality while preserving every word frequency."""
from fast_memory import sample,quantized,fit_predict
import random
import json
from pathlib import Path
from statistics import mean

def build(seed):
    rng = random.Random(seed)
    vocab = [f'{i:012x}' for i in rng.sample(range(1<<40),65536)]
    important,other = vocab[:13],vocab[13:]
    background = other*3
    rng.shuffle(background)
    inserts = important*27
    rng.shuffle(inserts)
    for name,portion in [('uniform',1.),('quarter',.25),('cluster',.01)]:
        end = int(len(background)*portion)
        a = background[:end]+inserts
        rng.shuffle(a)
        yield name,' '.join(a+background[end:]),set(important)


def main():
    results = []
    for seed in range(901,906):
        for layout,body,truth in build(seed):
            for mode,fit,shuffle in [('float',fit_predict,False),('int8',quantized,False),
                                     ('random_folds',quantized,True)]:
                selected = sample(body,fit=fit,shuffle=shuffle).split()
                results.append(dict(seed=seed,layout=layout,method=mode,
                                    coverage=len(set(selected)&truth)/len(truth),
                                    precision=mean(w in truth for w in selected)))
    for layout in ('uniform','quarter','cluster'):
        for method in ('float','int8','random_folds'):
            rows = [r for r in results if r['layout']==layout and r['method']==method]
            print(layout,method,[round(mean(r[k] for r in rows),4) for k in ('coverage','precision')])
    Path('results/sampler_stress.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results),encoding='utf8')


if __name__=='__main__':
    main()

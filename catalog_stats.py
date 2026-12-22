"""Paired effects for the fixed-record metadata pilot, by question."""
from pathlib import Path
from math import comb
import random
from statistics import mean
import sys
from catalog_bench import read,score,CONDITIONS


def sign(a,b):
    w = sum(x>y for x,y in zip(a,b))
    l = sum(x<y for x,y in zip(a,b))
    return w,l,min(1,2*sum(comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))


def report(root):
    keys = {r['qid']:r for r in read(root/'judge/keys.jsonl')}
    results = {}
    for method in ('bm25','linked','repair'):
        path = Path('results',f'catalog_{method}.jsonl')
        print(method,score(root,path))
        for r in read(path):
            q = r['qid']
            results[method,q,r['condition']] = int(set(keys[q]['support'])<=set(r['hits']))
    for task in ('squad','hotpot'):
        qs = [q for q,k in keys.items() if k['task']==task]
        def arm(m,c):
            return [results[m,q,c] if c!='all' else min(results[m,q,k] for k in CONDITIONS) for q in qs]
        for c in ('clean','shuffled','all'):
            print(task,c,'linked vs bm25',sign(arm('linked',c),arm('bm25',c)),
                  'repair vs bm25',sign(arm('repair',c),arm('bm25',c)))
        differences = [results['linked',q,'clean']-results['bm25',q,'clean']
                       -results['linked',q,'shuffled']+results['bm25',q,'shuffled'] for q in qs]
        rng = random.Random(407)
        draws = sorted(sum(rng.choices(differences,k=len(qs)))/len(qs) for _ in range(20000))
        print(task,'interaction',mean(differences),draws[500],draws[19499])


if __name__=='__main__':
    report(Path(sys.argv[1]))

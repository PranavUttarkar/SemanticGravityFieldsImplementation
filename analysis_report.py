"""Compare a complete local arm with archived SGF on exactly the same inputs."""
import argparse
import json
from pathlib import Path
import numpy as np
from reference import rows, score
from sweep import load_results, TASKS


def paired_bootstrap(scores, samples=10000):
    rng = np.random.default_rng(42)
    n_tasks, n_examples = scores.shape[:2]
    indices = rng.integers(n_examples, size=(samples,n_tasks,n_examples))
    boot = scores[np.arange(n_tasks)[None,:,None],indices].mean(axis=(1,2))
    return np.quantile(boot,[.025,.975],axis=0)


def compare(file,length,arm):
    actual = load_results(file,length,arm)
    targets = {(r['task'],r['index']):r for r in rows() if r['length']==length}
    if len(actual)!=65 or actual.keys()!=targets.keys():
        raise ValueError('Require exactly 13 tasks x 5 matched samples')
    matrix = []
    failures = []
    for task in TASKS:
        sub = []
        for i in range(5):
            y, ref = actual[task,i], targets[task,i]
            if y['input_sha256']!=ref['input_sha256'] or y['limit']!=128:
                raise ValueError(f'Invalid configuration for {task} {i}')
            observed = score(task,y['answer'],ref['reference'])
            if not np.isclose(observed,y['score']):
                raise ValueError(f'Inconsistent scoring for {task} {i}')
            sub.append([observed,ref['score'],observed-ref['score']])
            if observed<1:
                failures.append(dict(task=task,index=i,score=observed,delivery=y['delivered']))
        matrix.append(sub)
    a = 100*np.asarray(matrix)
    return dict(length=length,arm=arm,columns=['observed','published','difference'],
                means=a.mean(axis=(0,1)).round(3).tolist(),
                ci95=paired_bootstrap(a).round(3).tolist(),
                by_task=dict(zip(TASKS,a.mean(axis=1).round(3).tolist())),
                seconds=sum(row['seconds'] for row in actual.values()),
                max_sampled_tensor_bytes=max(row['cache_bytes_sampled'] for row in actual.values()),
                misses=failures)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('file',type=Path)
    p.add_argument('--length',type=int,default=4096)
    p.add_argument('--arm',default='sgf')
    args = p.parse_args()
    print(json.dumps(compare(args.file,args.length,args.arm),indent=2))

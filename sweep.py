"""Resumable five-shot main study. Separate directories for different revisions."""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from reference import rows

TASKS = list(dict.fromkeys(r['task'] for r in rows()))


def load_results(file, length, arm):
    out = {}
    if file.exists():
        with file.open(encoding='utf8') as f:
            for line in f:
                r = json.loads(line)
                if r['length']==length and r['arm']==arm:
                    key = r['task'], r['index']
                    if key in out:
                        raise ValueError(f'Duplicate {key}')
                    out[key] = r
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--length', type=int, default=4096)
    p.add_argument('--arm', default='sgf', choices=['sgf','field','recall','full','stream','grouped','linked','titles','hybrid'])
    p.add_argument('--tasks', nargs='+', choices=TASKS, default=TASKS)
    p.add_argument('--output', type=Path, default=Path('runs/main.jsonl'))
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--report', action='store_true')
    args = p.parse_args()
    length = args.length
    if args.arm=='full' and length>131072:
        p.error('Full KV beyond the trained range')
    refs = {(r['task'],r['index']):r for r in rows() if r['length']==length}
    if len(refs)!=65:
        p.error('Length absent in main study')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    env = dict(os.environ, PYTHONUTF8='1')
    done = load_results(args.output, length, args.arm)
    # Generate and validate everything before the first inference.
    pending_tasks = []
    for task in args.tasks:
        if args.report:
            break
        path = Path('runs')/str(length)/task/'validation.jsonl'
        if not path.exists():
            subprocess.run([sys.executable,'generate.py','--length',str(length),'--task',task],
                           check=True,env=env)
        verified = set()
        with path.open(encoding='utf8') as f:
            for line in f:
                sample = json.loads(line)
                i = sample['index']
                ref = refs[task,i]
                if (hashlib.sha256(sample['input'].encode()).hexdigest()!=ref['input_sha256']
                        or sample['outputs']!=ref['reference'] or i in verified):
                    raise ValueError(f'Mismatch {task} {i}')
                verified.add(i)
        if verified!=set(range(5)):
            raise ValueError(f'Missing samples for {task}')
        print('Verified', task, length, flush=True)
        pending = [str(i) for i in sorted(verified) if (task,i) not in done]
        if pending and not args.check_only:
            pending_tasks.append((task, pending))
    for task, pending in pending_tasks:
        subprocess.run([sys.executable,'-u','run.py','--length',str(length),'--task',task,
                        '--arms',args.arm,'--output',str(args.output),'--indices',*pending],
                       check=True,env=env)
    if args.check_only:
        return
    found = load_results(args.output,length,args.arm)
    for key, row in found.items():
        if refs[key]['input_sha256']!=row['input_sha256'] or row['limit']!=128:
            raise ValueError(f'Incompatible result {key}')
    for task in TASKS:
        values = [r['score'] for (t,_),r in found.items() if t==task]
        if values:
            print(task, len(values), round(100*statistics.mean(values),2))
    if found.keys()==refs.keys():
        print('Complete macro average', round(100*statistics.mean(r['score'] for r in found.values()),2))
    else:
        print('Incomplete',len(found),'of 65')


if __name__=='__main__':
    main()

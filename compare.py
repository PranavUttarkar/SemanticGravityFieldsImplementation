"""Compare answers on identical prompts. Include errors ignored by substring recall."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from reference import rows, score


def numbers(text):
    # Deliberately narrow diagnostic for RULER's multi-answer number tasks.
    return set(re.findall(r'(?<!\d)\d{7}(?!\d)',re.sub(r'(?<=\d),(?=\d)','',text)))


def read(path, arm, length, refs):
    result = {}
    with path.open(encoding='utf8') as f:
        for row in map(json.loads,f):
            if row['arm']!=arm or row['length']!=length:
                continue
            key = row['task'],row['index']
            ref = refs[key]
            if key in result or row['input_sha256']!=ref['input_sha256']:
                raise ValueError(f'Duplicate or mismatch {key}')
            if abs(row['score']-score(key[0],row['answer'],ref['reference']))>1e-6:
                raise ValueError(f'Score mismatch {key}')
            result[key] = row
    return result


def compare(old,new,refs):
    from analysis_report import paired_bootstrap
    if old.keys()!=new.keys() or not new:
        raise ValueError('Both arms must cover the same nonempty sample set')
    keys=sorted(new)
    tasks=sorted(set(t for t,i in keys))
    if any((t,i) not in new for t in tasks for i in range(5)):
        raise ValueError('Require all five examples per included task')
    diff = np.array([100*(new[k]['score']-old[k]['score']) for k in keys]).reshape(-1,5)
    diagnostics = {}
    for name,arm in [('before',old),('after',new)]:
        exact,extras,wrong=[],[],[]
        for key in keys:
            if key[0] not in ('niah_multivalue','niah_multiquery'):
                continue
            found=numbers(arm[key]['answer'])
            target=set(refs[key]['reference'])
            exact.append(found==target)
            extras.append(len(found-target))
            if found-target:
                wrong.append(key)
        if exact:
            diagnostics[name]=dict(samples=len(exact),exact_numeric_sets=sum(exact),
                                   extra_seven_digit_values=sum(extras),samples_with_extras=wrong)
    return dict(samples=len(keys),mean_change_pp=round(diff.mean(),3),
                ci95_pp=paired_bootstrap(diff).round(3).tolist(),
                changed_tasks={t:round(float(d),3) for t,d in zip(tasks,diff.mean(1)) if d},
                improved=int((diff>0).sum()),regressed=int((diff<0).sum()),numeric_check=diagnostics)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('before',type=Path)
    parser.add_argument('after',type=Path)
    parser.add_argument('--arms',nargs=2,default=['sgf','linked'])
    parser.add_argument('--length',type=int,default=4096)
    args=parser.parse_args()
    refs={(r['task'],r['index']):r for r in rows() if r['length']==args.length}
    before,after=(read(p,a,args.length,refs) for p,a in zip([args.before,args.after],args.arms))
    print(json.dumps(compare(before,after,refs),indent=2))

"""Re-score raw generations and separate hash-matched and variant cohorts."""
from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median
from reference import rows, score


def summarize(path, verify=False):
    refs = {(r['length'],r['task'],r['index']):r for r in rows()}
    groups = defaultdict(list)
    seen = set()
    for r in map(json.loads, Path(path).read_text(encoding='utf8').splitlines()):
        k = r['length'],r['task'],r['index']
        ref = refs[k]
        match = r['input_sha256'] == ref['input_sha256']
        assert match == r.get('matched',True)
        arm = r['method'],r.get('brief',False),r.get('lean',False)
        assert (arm,k) not in seen
        seen.add((arm,k))
        if verify:
            with open(f'runs/{k[0]}/{k[1]}/validation.jsonl',encoding='utf8') as f:
                sample = next(s for s in map(json.loads,f) if s['index']==k[2])
            assert hashlib.sha256(sample['input'].encode()).hexdigest()==r['input_sha256']
            assert score(k[1],r['answer'],sample['outputs'])==r['score']
        if match:
            assert score(k[1],r['answer'],ref['reference'])==r['score']
        r['paper'] = ref['score'] if match else None
        t = r['timings']
        r['seconds'] = r['retrieval_s']+(t['prompt_ms']+t['predicted_ms'])/1000
        groups[arm,k[0],match].append(r)
    for (arm,n,match),rs in sorted(groups.items()):
        print(arm,n,'matched' if match else 'variant',len(rs),
              'score',round(mean(r['score'] for r in rs)*100,2),
              'paper',round(mean(r['paper'] for r in rs)*100,2) if match else 'n/a',
              'median prompt',median(r['prompt_tokens'] for r in rs),
              'max prompt',max(r['prompt_tokens'] for r in rs),
              'median retrieval %.3fs, with inference %.3fs' % (
                  median(r['retrieval_s'] for r in rs),median(r['seconds'] for r in rs)))
        for task in sorted(set(r['task'] for r in rs)):
            subset = [r for r in rs if r['task']==task]
            print(' ',task,len(subset),round(mean(r['score'] for r in subset)*100,2),
                  round(mean(r['paper'] for r in subset)*100,2) if match else '-')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('file')
    parser.add_argument('--verify',action='store_true')
    args = parser.parse_args()
    summarize(args.file,args.verify)

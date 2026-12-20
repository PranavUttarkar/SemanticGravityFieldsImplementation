"""Audit the published observations independently of inference."""
import hashlib
import json
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = 'SGF_reference_package_v1/'
SHA = '2addc46e97ad5ff037540ff4fd2897339e3d5e0dacef8d84e809b77020ca780f'


def archive():
    p = Path('.models/ref.zip')
    if hashlib.sha256(p.read_bytes()).hexdigest() != SHA:
        raise ValueError('Unexpected reference archive')
    return zipfile.ZipFile(p)


def rows(name='sgf_4k_4m'):
    with archive() as z:
        for line in z.open(ROOT + 'ruler/' + name + '.jsonl'):
            yield json.loads(line)


def score(task, answer, refs):
    hits = [ref.lower() in answer.lower() for ref in refs]
    return float(any(hits)) if task.startswith('qa') else statistics.mean(hits)


def audit():
    hashes = {}
    for arm in ['sgf_4k_4m', 'full_kv_4k_128k', 'streaming_4k_128k']:
        grouped = defaultdict(list)
        seen = set()
        mismatches = 0
        for r in rows(arm):
            key = r['length'], r['task'], r['index']
            assert key not in seen and r['ok']
            seen.add(key)
            assert hashes.setdefault(key, r['input_sha256']) == r['input_sha256']
            metric = score(r['task'], r['answer'], r['reference'])
            mismatches += abs(metric - r['score']) > 1e-5
            grouped[key[0]].append(r['score'])
        assert len(seen) == (715 if arm.startswith('sgf') else 390)
        print(arm, 'rescoring differences', mismatches)
        for n, values in sorted(grouped.items()):
            assert len(values) == 65
            print(n, round(100 * statistics.mean(values), 2))


if __name__ == '__main__':
    audit()

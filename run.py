import argparse
import hashlib
import json
import re
import tempfile
import time
from pathlib import Path
import torch
from field import Config
from gemma import Gemma
from orbital import Orbit, rehydrate
from reference import ROOT, archive, rows, score


def statements(text):
    # Preserve complete short sentences, including their trailing spaces.
    # Keep independent list entries together for frequencies and assignments.
    for line in re.finditer(r'[^\n]*\n|[^\n]+$', text):
        raw = line.group()
        if len(raw) <= 192:
            yield raw
            continue
        for sentence in re.finditer(r'.+?(?:[.!?]\s+(?=[A-Z])|\Z)', raw, re.S):
            unit = sentence.group()
            while len(unit)>192:
                cut = unit.rfind(' ',0,192)+1 or 192
                yield unit[:cut]
                unit = unit[cut:]
            if unit:
                yield unit


def evaluate(model, prompt, arm, cfg, limit):
    with archive() as z:
        instruction = json.loads(z.read(ROOT+'system_prompts.json'))['ruler_and_deep4y']['text']
    system = model.ids('<bos><|turn>system\n' + instruction + '<turn|>\n')
    body, sep, question = prompt.rpartition('\n')
    if not sep:
        raise ValueError('Expected a newline before question')
    head = system + model.ids('<|turn>user\n')
    prefix = head + model.ids(body + sep)
    tail = model.ids(question + '<turn|>\n<|turn>model\n')
    if arm == 'stream':
        prefix = prefix[:4] + prefix[-(1020-len(tail)):]
    cache = model.cache(cfg, full=arm in ('full', 'stream'))
    peak = 0
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'store.sqlite'
        orbit = Orbit(path) if arm in ('sgf', 'recall', 'grouped') else None
        units = statements(body + sep)
        pending = next(units, None)
        consumed = len(head)
        for start in range(0, len(prefix), cfg.bridge):
            block = prefix[start:start+cfg.bridge]
            model.feed(cache, block, False)
            if orbit:
                while pending:
                    text = pending
                    n = len(model.ids(text))
                    if consumed+n > start+len(block) and start+len(block)<len(prefix):
                        break
                    consumed += n
                    orbit.write(text, consumed)
                    pending = next(units, None)
            peak = max(peak, sum(f.nbytes() for f in cache))
            if start % 8192 == 0:
                print(arm, start, peak, flush=True)
        selected = []
        if orbit:
            selected = orbit.pick(question, len(prefix)-len(cache[4].exact)+cfg.anchor)
            orbit.close()
            selected = rehydrate(model, cache, system, selected, grouped=arm=='grouped')
        peak = max(peak, sum(f.nbytes() for f in cache))
        answer = model.generate(cache, tail, limit)
        return dict(answer=answer, prompt_tokens=len(prefix)+len(tail),
                    cache_bytes_sampled=max(peak, sum(f.nbytes() for f in cache)),
                    disk_bytes=path.stat().st_size if orbit else 0,
                    recall_tokens=len(cache[4].pool), selected=selected)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--arms', nargs='+', default=['sgf'], choices=['sgf','field','stream','full','recall','grouped'])
    p.add_argument('--length', type=int, default=4096)
    p.add_argument('--task', default='niah_single_1')
    p.add_argument('--indices', nargs='+', type=int, default=[0])
    p.add_argument('--limit', type=int, default=128)
    p.add_argument('--output', default='runs/results.jsonl')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--bias', type=float, default=0.5)
    args = p.parse_args()
    torch.set_num_threads(6)
    ref = {r['index']: r for r in rows() if r['length']==args.length and r['task']==args.task}
    model = Gemma(device=args.device)
    with open(f'runs/{args.length}/{args.task}/validation.jsonl', encoding='utf8') as file:
        for line in file:
            sample = json.loads(line)
            i = sample['index']
            if i not in args.indices:
                continue
            digest = hashlib.sha256(sample['input'].encode()).hexdigest()
            if digest != ref[i]['input_sha256'] or sample['outputs'] != ref[i]['reference']:
                raise ValueError('Input or reference mismatch')
            for arm in args.arms:
                cfg = Config(wells=0 if arm=='recall' else 384, mass_bias=args.bias)
                start = time.monotonic()
                result = evaluate(model, sample['input'], arm, cfg, args.limit)
                records = result.pop('selected')
                result.update(arm=arm, index=i, length=args.length, task=args.task,
                              input_sha256=digest, seconds=round(time.monotonic()-start, 2),
                              delivered=score(args.task, ' '.join(records), sample['outputs']),
                              score=score(args.task, result['answer'], sample['outputs']),
                              device=args.device, dtype=str(model.w['norm.weight'].dtype),
                              limit=args.limit, bias=args.bias)
                print(result, flush=True)
                with open(args.output, 'a', encoding='utf8') as out:
                    print(json.dumps(result), file=out)

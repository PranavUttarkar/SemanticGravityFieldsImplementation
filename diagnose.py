"""Measure selection and exact-tail availability without generating answers."""
import argparse
import json
import statistics
import re
from tokenizers import Tokenizer
from run import statements, spans
from orbital import Orbit
from reference import score, rows
import hashlib


def diagnose(length, task, tokenizer, expected, split):
    with open(f'runs/{length}/{task}/validation.jsonl',encoding='utf8') as f:
        for line in f:
            row = json.loads(line)
            i = row['index']
            if hashlib.sha256(row['input'].encode()).hexdigest()!=expected[task,i]:
                raise ValueError('Wrong input')
            body,sep,prompt = row['input'].rpartition('\n')
            encoded = tokenizer.encode(body+sep,add_special_tokens=False)
            ids = encoded.ids
            # 47 system + 3 user markup tokens. Full chunks can leave a
            # partial bridge when the first chunk includes the anchor.
            exact = len(ids)+3
            for end in range(128,len(ids)+51,128):
                if end-47>=512:
                    exact = 384+len(ids)+50-end
            if exact>=512:
                exact=384
            boundary = len(ids)+50-exact
            store = Orbit(':memory:')
            if split=='aligned':
                for unit, first, end in spans(body+sep,encoded.offsets,50):
                    store.write(unit,first+1)
            else:
                units = (re.findall(r'[^\n]{1,192}(?=\s|$)\s*|\n+|[^\n]{1,192}',body+sep)
                         if split=='fixed' else statements(body+sep,False))
                position = 50
                for unit in units:
                    position += len(tokenizer.encode(unit,add_special_tokens=False).ids)
                    store.write(unit,position)
            picks = store.pick(prompt,boundary)
            store.close()
            pool = []
            budget = 128
            for unit,_ in picks:
                cost = len(tokenizer.encode(unit,add_special_tokens=False).ids)
                if cost <= budget:
                    pool.append(unit)
                    budget -= cost
            tail = tokenizer.decode(ids[-exact:])
            refs = row['outputs']
            yield [score(task,s,refs) for s in (' '.join(pool),tail,' '.join(pool+[tail]))]


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--length', type=int, default=4096)
    args=p.parse_args()
    tok=Tokenizer.from_file('.models/gemma/tokenizer.json')
    expected={(r['task'],r['index']):r['input_sha256'] for r in rows() if r['length']==args.length}
    for task in dict.fromkeys(t for t,_ in expected):
        for split in ['fixed','sentence','aligned']:
            metrics=list(diagnose(args.length,task,tok,expected,split))
            if len(metrics)!=5:
                raise ValueError('Incomplete task')
            pool,tail,union=[round(statistics.mean(col),4) for col in zip(*metrics)]
            print(json.dumps(dict(task=task,length=args.length,split=split,
                                  pool=pool,tail=tail,combined=union)))

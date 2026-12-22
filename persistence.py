"""Test whether preferring updates also erases relevant unchanged information."""
from pathlib import Path
import json
import numpy as np
from latest import pool,last_probability


def recommend(texts,q,w):
    ids,x = pool(texts,q)
    if not len(ids):
        return dict.fromkeys(('bm','recent','relative','decay','last','guard'),-1)
    p = 1/(1+np.exp(-w[0]-x@w[1:]))
    confidence = np.clip(.9*x[:,0]**2,0,1)
    # Equal prior mass on stable and replaced facts.
    current = last_probability(ids,p)
    stable = p/p.sum()
    guarded = stable+current
    return dict(guard=ids[np.argmax(guarded)],bm=ids[0],recent=max(ids[:3]),
                relative=ids[np.argmax(last_probability(ids,confidence))],
                decay=ids[np.argmax(x[:,0]*2**(ids/len(texts)))],
                last=ids[np.argmax(current)])


def run():
    w = np.array(json.loads(Path('weights/latest.json').read_text()))
    data = json.loads(Path('runs/lme.json').read_text(encoding='utf8'))
    with open('results/world_persistence.jsonl','w') as f:
        for d in data:
            kind = d['question_type']
            if kind not in ('knowledge-update','single-session-user') or d['question_id'].endswith('_abs'):
                continue
            turns = [(date,' '.join(t['content'].split()),bool(t.get('has_answer')))
                     for date,s in sorted(zip(d['haystack_dates'],d['haystack_sessions']),key=lambda z:z[0])
                     for t in s if t['role']=='user' and t['content'].strip()]
            dates = sorted({date for date,_,ok in turns if ok})
            if len(dates)!=(2 if kind=='knowledge-update' else 1):
                continue
            cut = next(i for i,t in enumerate(turns) if t[0]==dates[1]) if len(dates)==2 else len(turns)
            texts = [s for _,s,_ in turns]
            before = recommend(texts[:cut],d['question'],w)
            after = recommend(texts,d['question'],w)
            def hit(i,date):
                return int(i>=0 and turns[i][2] and turns[i][0]==date)
            row = dict(id=d['question_id'],kind=kind)
            for k,i in before.items():
                a,b = hit(i,dates[0]),hit(after[k],dates[-1])
                row[k] = dict(first=a,updated=b,switch=a*b,stale=int(len(dates)>1)*hit(after[k],dates[0]))
            f.write(json.dumps(row)+'\n')


if __name__=='__main__':
    run()

"""Paired 4M readout choices and expansion beyond the initial context.

The routing model sees only evidence/query features and span confidence.
Its training cohort is the 240 archived questions, its transfer cohort
the 80 questions from a different corpus and prompt protocol.
"""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import re
import time
import numpy as np
from utility_ceiling import read
from span_trial import Span,word_f1
from page_trial import LearnedPages,rank,render,reveal,digest,metrics
from support_check import Tokens


def features(q,answer,confidence,shown,hits):
    words = set(re.findall(r'\w+',q.casefold()))
    evidence = set(re.findall(r'\w+',shown.casefold()))
    overlap = len(words & evidence)/max(1,len(words))
    a = set(re.findall(r'\w+',answer.casefold()))
    coverage = [len(words & set(re.findall(r'\w+',s.casefold())))/max(1,len(words)) for s,_ in hits[:3]]
    scores = [score for _,score in hits[:3]]
    scores += [-10]*(3-len(scores))
    coverage += [0]*(3-len(coverage))
    return [confidence,np.log1p(len(words)),np.log1p(len(a)),len(a&words)/max(1,len(a)),
            overlap,*coverage,*scores,scores[0]-scores[1],scores[1]-scores[2]]


def collect():
    span,tok = Span(),Tokens()
    with Path('results/span_routes.jsonl').open('w') as f:
        for second in (True,False):
            body,n,c = json.loads(Path('runs/secondcache.json' if second else 'runs/pagecache.json').read_text())
            sha = digest(body)
            records = read('control_examples') if second else [r for r in read('unified_budget') if r['method']=='adaptive']
            with closing(LearnedPages(body)) as store:
                for r,(q,refs,gold) in zip(records,reveal(set(map(tuple,c)),second=second),strict=True):
                    assert r['source']==sha and r['question_hash']==digest(q) and r['actual']==n
                    start = time.perf_counter()
                    hits = store.select(q)
                    selected = [s for j,(s,v) in enumerate(hits[:3]) if j==0 or v>=-2.2]
                    ids = render(tok,selected)
                    assert len(ids)==r['evidence'] and int(gold<=set(selected))==r['support']
                    lookup = time.perf_counter()-start
                    shown = tok.tok.decode(ids)
                    start = time.perf_counter()
                    ans,conf = span.answer(q,shown)
                    span_ms = 1000*(time.perf_counter()-start)
                    row = dict(id=digest(q),task=r['task'],demos=second,x=features(q,ans,conf,shown,hits),
                               span=metrics(ans,refs)['em'],span_f1=word_f1(ans,refs),gemma=r['em'],
                               gemma_f1=word_f1(r['answer'],refs),span_ms=span_ms,lookup_ms=1000*lookup,
                               gemma_ms=1000*(r['total']-r['lookup']))
                    # A separately encoded paragraph can avoid competition among unrelated spans.
                    start = time.perf_counter()
                    candidates = []
                    for i,(text,score) in enumerate(hits[:6]):
                        s,p = span.answer(q,text)
                        candidates.append((p*max(.05,1/(1+np.exp(-score))),s,i))
                    _,s,winner = max(candidates,default=(0,'',0))
                    row.update(expanded=metrics(s,refs)['em'],expanded_f1=word_f1(s,refs),
                               expanded_ms=1000*(time.perf_counter()-start),winner=winner,
                               expanded_tokens=sum(len(tok.ids(t)) for t,_ in hits[:6]))
                    print(json.dumps(row),file=f,flush=True)


def evaluate():
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    rows = read('span_routes')
    assert len(rows)==320 and len({r['id'] for r in rows})==320
    train,test = [r for r in rows if r['demos']],[r for r in rows if not r['demos']]
    center = StandardScaler().fit([r['x'] for r in train])
    x = center.transform([r['x'] for r in train])
    target = np.array([r['span_f1']-r['gemma_f1'] for r in train])
    fit = Ridge(alpha=30).fit(x,target)
    model = dict(mean=center.mean_.tolist(),scale=center.scale_.tolist(),coef=fit.coef_.tolist(),offset=fit.intercept_)
    Path('weights/span_route.json').write_text(json.dumps(model,indent=2)+'\n')
    y = center.transform([r['x'] for r in test])
    predicted = fit.predict(y)
    for name,mask in [('gemma',np.zeros(len(test),bool)),('span',np.ones(len(test),bool)),
                      ('confidence',np.array([r['x'][0]>=.5 for r in test])),
                      ('learned',predicted>=0),('utility-cost',predicted>=-.05)]:
        a = [r['span' if m else 'gemma'] for r,m in zip(test,mask)]
        b = [r['span_f1' if m else 'gemma_f1'] for r,m in zip(test,mask)]
        # Mixed-hardware replay estimate including the span on every routed query.
        ms = [r['lookup_ms']+(0 if name=='gemma' else r['span_ms'])+(r['gemma_ms'] if not m else 0)
              for r,m in zip(test,mask)]
        print(name,sum(mask),sum(a),round(float(np.mean(b)),4),round(float(np.mean(ms)),2))
    for group in (train,test):
        for d in ('squad','hotpot'):
            g = [r for r in group if r['task']==d]
            print('expansion',len(group),d,len(g),sum(r['span'] for r in g),sum(r['expanded'] for r in g),
                  round(float(np.mean([r['expanded_f1'] for r in g])),4),round(float(np.mean([r['expanded_ms'] for r in g])),2))


if __name__=='__main__':
    import sys
    if '--run' in sys.argv:
        collect()
    evaluate()

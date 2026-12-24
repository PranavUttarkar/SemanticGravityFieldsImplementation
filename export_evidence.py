"""Export a gold-free ordered evidence bundle for matched reader comparisons."""
from pathlib import Path
from contextlib import closing
import json,time
import numpy as np
from xgboost import XGBClassifier
from musique_trial import prepare
from musique_graph import search
from learned_pages import LearnedPages
from clean import digest
from support_check import Tokens


def export():
    body,n,cases=prepare()
    source=digest(body)
    tok=Tokens()
    classifier=XGBClassifier()
    classifier.load_model('weights/musique_graph.json')
    Path('runs').mkdir(exist_ok=True)
    with closing(LearnedPages(body)) as store,Path('runs/joint_evidence.jsonl').open('w',encoding='utf8') as raw,Path('results/joint_manifest.jsonl').open('w',encoding='utf8') as manifest:
        for r in cases[800:920]:
            q=r['q']
            for arm in ('linked','graph'):
                start=time.perf_counter()
                if arm=='linked':
                    passages=[s for s,_ in store.select(q)[:4]]
                else:
                    pool,x=search(store,q)
                    score=classifier.predict_proba(x)[:,1]
                    passages=[pool[i] for i in np.argsort(-score,kind='stable')[:4]]
                elapsed=time.perf_counter()-start
                excerpts=[tok.ids(s+'\n\n')[:180] for s in passages]
                row=dict(id=r['id'],question_hash=digest(q),source=source,actual=n,method=arm,
                         ordered_passages=[digest(s) for s in passages],
                         excerpt_hashes=[digest(tok.tok.decode(t)) for t in excerpts],
                         gemma_evidence_tokens=sum(map(len,excerpts)),lookup_ms=elapsed*1000)
                print(json.dumps(row),file=manifest,flush=True)
                print(json.dumps(dict(**row,question=q,excerpts=[tok.tok.decode(t) for t in excerpts]),ensure_ascii=False),file=raw,flush=True)
    print('240 paired reader inputs, no labels',flush=True)


if __name__=='__main__':export()

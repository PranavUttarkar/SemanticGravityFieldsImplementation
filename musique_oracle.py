"""Diagnostic using annotated subquestions, never reference intermediate answers."""
import json,time
from pathlib import Path
from contextlib import closing
import numpy as np
from musique_trial import prepare
from musique_plan import execute
from learned_pages import LearnedPages
from span_trial import Span,word_f1
from page_trial import normalize


def main():
    body,n,cases=prepare()
    records={r['id']:r for r in map(json.loads,Path('runs/musique_dev.jsonl').read_text(encoding='utf8').splitlines())}
    span=Span()
    with closing(LearnedPages(body)) as store,Path('results/musique_oracle.jsonl').open('w') as f:
        for j,r in enumerate(cases[920:1120]):
            q,gold=r['q'],set(r['gold'])
            # Access to human decompositions is permitted only for this diagnostic.
            plan=[step['question'] for step in records[r['id']]['question_decomposition']]
            base=[s for s,_ in store.select(q)[:6]]
            start=time.perf_counter()
            selected,calls=execute(store,span,q,plan)
            row=dict(id=r['id'],required=len(gold),steps=len(plan),span_calls=calls,
                     ms=1000*(time.perf_counter()-start))
            for arm,docs in [('base',base),('oracle_plan',selected)]:
                row[arm]=[len(gold&set(docs)),int(gold<=set(docs))]
                answer,_=span.answer(q,'\n\n'.join(docs))
                row[arm+'_em']=int(normalize(answer) in set(map(normalize,r['refs'])))
                row[arm+'_f1']=word_f1(answer,r['refs'])
            print(json.dumps(row),file=f,flush=True)
            if j%50==0:print(j,flush=True)


if __name__=='__main__':main()

"""Post-hoc check of passage coverage. Never use this as a generated answer score."""
from audit_unified import inputs,load
from unified import Unified,Ranker
from support_check import Tokens
from clean import digest
from reference import score
import json
import sys


def run(out):
    model = Tokens()
    rank = Ranker()
    task = 'qa_1'
    for split in ('learn','offset','blind','holdout'):
        known = {r['index']:r for r in load(split) if r['task']==task and r['method']=='unified'}
        with inputs(split,task).open(encoding='utf8') as f:
            for x in map(json.loads,f):
                b,_,q = x['input'].rpartition('\n')
                sha = digest(x['input'])
                assert sha==known[x['index']]['source']
                for arm in ('learn','coverage'):
                    store = Unified(b,True if arm=='learn' else 'coverage')
                    try:
                        tokens = store.retrieve(model,q,rank)
                        passage = model.tok.decode(tokens)
                        row = dict(split=split,arm=arm,index=x['index'],source=sha,disk=store.disk,
                                   evidence=len(tokens),reranked=store.reranked,
                                   contains_reference=score(task,passage,x['outputs']))
                        print(json.dumps(row),file=out,flush=True)
                    finally:
                        store.close()


if __name__=='__main__':
    with open(sys.argv[1],'x',encoding='utf8') as f:
        run(f)

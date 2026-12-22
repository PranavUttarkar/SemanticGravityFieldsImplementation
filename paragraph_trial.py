"""Compare equal-budget readers on questions selected after both stores are built."""
import json
from pathlib import Path
import sys
from statistics import mean
import torch
from clean import digest
from doc_memory import BM25,ParagraphMemory
from hybrid import branch,retained
from reference import score
from reuse import chat,clock,feed
from shared_qa import corpus,reveal

METHODS = ['bm25','paragraph','edge']


@torch.inference_mode()
def evaluate(model):
    body,n,chosen = corpus(model)
    sha = digest(body)
    head = chat(model)
    head = head[:-len(model.ids('<turn|>\n<|turn>user\n'))]+model.ids(' Answer only the final question. Return just the requested answers, with no explanation or repetition of examples.<turn|>\n<|turn>user\n')
    directive = model.ids('Use these excerpts. Give the shortest complete answer in the exact wording of the source, preserving list order. If asked a yes/no question, answer Yes or No.\n')
    prefix = model.cache(full=True)
    start = clock()
    feed(model,prefix,head)
    overhead = clock()-start
    stores = {}
    for name,cls in [('bm25',BM25),('paragraph',ParagraphMemory)]:
        start = clock()
        store = cls(body)
        stores[name] = store,clock()-start+overhead
        print('sealed',name,store.disk,flush=True)
    stores['edge'] = stores['paragraph']
    with open('/kaggle/working/paragraph.jsonl','x') as f:
        for i,(question,refs) in enumerate(reveal(chosen,alternate=True)):
            task = 'hotpot' if i%2 else 'squad'
            tail = model.ids('\n'+question+'<turn|>\n<|turn>model\n')
            for method in METHODS[i%3:]+METHODS[:i%3]:
                store,setup = stores[method]
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                start = clock()
                cache = branch(prefix)
                if method=='bm25':
                    ids = store.retrieve(model,question)
                else:
                    ids = store.retrieve(model,question,edges=method=='edge')
                lookup = clock()-start
                feed(model,cache,directive+ids)
                answer = model.generate(cache,tail,64)
                total = clock()-start
                r = dict(task=task,index=i,method=method,source=sha,actual=n,question_hash=digest(question),
                         score=score('qa',answer,refs),answer=answer,setup=setup,lookup=lookup,total=total,
                         disk=store.disk,resident=retained(prefix),active=retained(cache),evidence=len(ids),
                         peak_delta=torch.cuda.max_memory_allocated()-before)
                print(json.dumps(r),file=f,flush=True)
                print(task,i,method,r['score'],flush=True)
                del cache
    stores['bm25'][0].close()
    stores['paragraph'][0].close()


def check(path=None):
    from support_check import Tokens
    model = Tokens()
    body,n,chosen = corpus(model)
    if path:
        rows = list(map(json.loads,Path(path).read_text(encoding='utf8').splitlines()))
        cases = list(reveal(chosen,alternate=True))
        sha = digest(body)
        assert len(rows)==len(cases)*3
        for r in rows:
            q,refs = cases[r['index']]
            assert r['source']==sha and r['actual']==n and r['question_hash']==digest(q)
            assert r['score']==score('qa',r['answer'],refs)
        for method in METHODS:
            arm = [r for r in rows if r['method']==method]
            assert sorted(r['index'] for r in arm)==list(range(len(cases)))
            print(method,[sum(r['score'] for r in arm if r['index']%2==i) for i in range(2)],
                  arm[0]['disk'],arm[0]['setup'],*[mean(r[k] for r in arm) for k in ('lookup','total','evidence')])
    else:
        cases = list(reveal(chosen))
        for cls in [BM25,ParagraphMemory]:
            store = cls(body)
            for edges in ([False,True] if cls==ParagraphMemory else [False]):
                start = clock()
                supports = []
                for question,refs in cases:
                    ids = store.retrieve(model,question,edges) if cls==ParagraphMemory else store.retrieve(model,question)
                    supports.append(score('qa',model.tok.decode(ids),refs))
                print(cls.__name__,edges,store.disk,clock()-start,sum(supports[::2]),sum(supports[1::2]))
            store.close()


if __name__=='__main__':
    check(*sys.argv[1:])

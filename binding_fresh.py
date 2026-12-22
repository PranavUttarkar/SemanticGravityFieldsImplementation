"""First live test of the exported ranker on additional questions."""
from contextlib import closing
import json, re, sys, time
from pathlib import Path
from binding_export import memory
from doc_memory import BM25
from clean import digest
from fit_pages import corpus
from shared_qa import sources,clean


def fresh(chosen):
    docs,train = corpus()
    seen = {digest(q) for q,_ in train}
    for path in [Path('weights/excluded.txt'),*Path('results').glob('*.jsonl')]:
        if path.name!='binding_fresh.jsonl':
            seen.update(re.findall('[0-9a-f]{64}',path.read_text(encoding='utf8')))
    titles = {d.partition('\n')[0].casefold() for d in docs if '\n' in d}
    bodies = {d.split('\n')[-1].casefold() for d in docs}
    single,multi = [],[]
    def add(group,q,support):
        if not support or not support<=chosen or any(t.casefold() in titles or b.casefold() in bodies for t,b in support):
            return
        if digest(q) in seen or digest('Question: '+q) in seen:
            return
        seen.add(digest(q))
        group.append((digest('binding-20261222'+q),q,{t+'\n'+b for t,b in support}))
    squad,hot = sources()
    for d in squad:
        for p in d['paragraphs']:
            for r in p['qas']:
                if r['answers']:
                    add(single,r['question'],{(clean(d['title'].replace('_',' ')),clean(p['context']))})
    for d in hot:
        contents = {t:(clean(t),clean(''.join(ss))) for t,ss in d['context']}
        add(multi,d['question'],{contents.get(t) for t,_ in d['supporting_facts']})
    print('eligible',len(single),len(multi),flush=True)
    for group,task in [(single,'squad'),(multi,'hotpot')]:
        for _,q,gold in sorted(group)[:200]:
            yield task,q,gold


if __name__=='__main__':
    if len(sys.argv)>1:
        body,n,c = json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))
    else:
        from shared_qa import corpus as evaluation
        from support_check import Tokens
        body,n,c = evaluation(Tokens())
    assert n==4194386
    with closing(memory(body)) as core, closing(BM25(body)) as bm:
        from learned_pages import Trees
        models = Trees('seed'),Trees('linked')
        original = core.first,core.second
        with open('results/binding_fresh.jsonl','w') as f:
            for task,q,gold in fresh(set(map(tuple,c))):
                row = dict(task=task,id=digest(q))
                for name,params in [('bm25',None),('core',original),('linked',models)]:
                    start = time.perf_counter()
                    if params:
                        core.first,core.second = params
                        hits = [s for s,_ in core.select(q)[:3]]
                        row[name+'_candidates'] = core.reranked
                    else:
                        hits = bm.rank(q)[:3]
                    row[name+'_ms'] = round(1000*(time.perf_counter()-start),3)
                    row[name] = int(gold<=set(hits))
                f.write(json.dumps(row)+'\n')

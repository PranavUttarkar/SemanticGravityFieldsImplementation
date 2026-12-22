"""One mixed corpus, 48 questions revealed after indexing. Separate from RULER."""
import json
import random
from pathlib import Path
import sys

from clean import digest
from reference import score

ROOT = Path('.models/RULER/scripts/data/synthetic/json')
SEED = 578613
N = 4194304


def sources():
    squad = json.loads((ROOT/'squad.json').read_text(encoding='utf8'))['data']
    hot = json.loads((ROOT/'hotpotqa.json').read_text(encoding='utf8'))
    return squad,hot


def clean(s):
    return ' '.join(s.split())


def corpus(model,seed=SEED):
    squad,hot = sources()
    docs = {(clean(t),clean(''.join(ss))) for d in hot for t,ss in d['context']}
    other = sorted(docs)
    rng = random.Random(seed)
    rng.shuffle(other)
    base = sorted({(clean(d['title'].replace('_',' ')),clean(p['context']))
                   for d in squad for p in d['paragraphs']})
    def format_doc(pair):
        return 'Entry\n'+pair[0]+'\n'+pair[1]+'\n\n'
    chosen = []
    size = 0
    for doc in base+other:
        chosen.append(doc)
        size += len(model.ids(format_doc(doc)))
        if size>=N:
            break
    rng.shuffle(chosen)
    body = ''.join(map(format_doc,chosen))
    n = len(model.ids(body))
    assert abs(n-N)<5000,n
    return body,n,set(chosen)


def reveal(chosen,alternate=False):
    # Support eligibility is used by the evaluator only. It is not stored
    # in the retrieval index or in the question seen by the model.
    squad,hot = sources()
    eligible = []
    for d in squad:
        for p in d['paragraphs']:
            for q in p['qas']:
                if not q['is_impossible']:
                    eligible.append((q['question'],[a['text'] for a in q['answers']]))
    rng = random.Random(SEED+(2 if alternate else 1))
    cohort = slice(2350,4900) if alternate else slice(300,2250)
    if alternate:
        # Exclude every question index previously sampled for the RULER blind set.
        excluded = set(random.Random(9042719).sample(range(2500,5900),16))
        eligible = [x for i,x in enumerate(eligible) if i not in excluded]
        hot = [x for i,x in enumerate(hot) if i not in excluded]
    single = rng.sample(eligible[cohort],24)
    multi = []
    for d in hot[cohort]:
        docs = {t:(clean(t),clean(''.join(ss))) for t,ss in d['context']}
        if all(docs.get(t) in chosen for t,_ in d['supporting_facts']):
            multi.append((d['question'],[d['answer']]))
    for a,b in zip(single,rng.sample(multi,24)):
        yield a
        yield b


def verify(path):
    from support_check import Tokens
    body,n,chosen = corpus(Tokens())
    sha = digest(body)
    tests = list(reveal(chosen))
    data = list(map(json.loads,open(path,encoding='utf8')))
    assert len(data)==len(tests)*3
    assert len({(r['method'],r['index']) for r in data})==len(data)
    for r in data:
        q,refs = tests[r['index']]
        assert r['source']==sha and r['actual']==n and r['question_hash']==digest(q)
        assert r['score']==score('qa',r['answer'],refs)
    for method in ('lexical','unified','fast'):
        rows = [r for r in data if r['method']==method]
        assert len(rows)==48
        print(n,method,[sum(r['score'] for r in rows if r['index']%2==i) for i in range(2)],
              'setup',rows[0]['setup'],'disk',rows[0]['disk'],
              'query',sum(r['total'] for r in rows)/48,'peak',max(r['peak_delta'] for r in rows))


def evaluate(model,ranker):
    from fanout import run
    body,n,chosen = corpus(model)
    sha = digest(body)
    with open('/kaggle/working/shared.jsonl','x') as f:
        def after_seal():
            for q,labels in reveal(chosen):
                current[:] = labels
                yield q,labels
        current = []
        def emit(r):
            task = ('squad','hotpot')[r['index']%2]
            r.update(task=task,source=sha,score=score('qa',r['answer'],current))
            print(json.dumps(r),file=f,flush=True)
            print(task,r['index'],r['method'],r['score'],flush=True)
        run(model,body,n,after_seal,emit,sparse=False,limit=64,unified=ranker,learn=True,ablate=True,fast=True)


if __name__=='__main__':
    if len(sys.argv)>1:
        verify(sys.argv[1])
    else:
        from support_check import Tokens
        body,n,chosen = corpus(Tokens())
        print(n,len(chosen),digest(body),len(list(reveal(chosen))))

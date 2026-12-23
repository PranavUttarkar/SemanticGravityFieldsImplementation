"""4M post-ingestion MuSiQue transfer with a fixed candidate pool and evidence budgets."""
import json,math,re,sys,time,random,hashlib
from collections import Counter
from contextlib import closing
from pathlib import Path
import numpy as np
from shared_qa import clean
from page_trial import digest
from learned_pages import LearnedPages
from doc_memory import BM25
from setup_data import download

SEED=143290
LENGTH=4194304


def prepare():
    from support_check import Tokens
    path=Path('runs/musique_dev.jsonl')
    download('https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/c8f4f8c9465fb69d31a8eae894c3fd509c4ca321/musique_ans_v1.0_dev.jsonl',str(path))
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b'
    rows=[json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]
    def doc(p):
        return clean(p['title'])+'\n'+clean(p['paragraph_text'])
    texts=sorted({doc(p) for r in rows for p in r['paragraphs']})
    random.Random(SEED).shuffle(texts)
    # Add question-independent distractors from the existing Wikipedia
    # collection. All MuSiQue passages precede sampling the filler.
    cache=Path('runs/pagecache.json')
    if cache.exists():
        _,_,filler=json.loads(cache.read_text())
    else:
        from shared_qa import corpus
        _,_,filler=corpus(Tokens())
    extra=sorted({title+'\n'+body for title,body in filler}-set(texts))
    random.Random(SEED+1).shuffle(extra)
    texts.extend(extra)
    tok=Tokens()
    selected=[]
    n=0
    for s in texts:
        length=len(tok.ids(s+'\n\n'))
        if n+length>LENGTH:
            break
        selected.append(s)
        n+=length
    random.Random(SEED+2).shuffle(selected)
    body='\n\n'.join(selected)+'\n\n'
    n=len(tok.ids(body))
    chosen=set(selected)
    cases=[]
    seen=set()
    for r in sorted(rows,key=lambda r:digest(str(SEED)+r['id'])):
        gold={doc(p) for p in r['paragraphs'] if p['is_supporting']}
        if r['answerable'] and gold<=chosen and r['question'] not in seen:
            seen.add(r['question'])
            cases.append(dict(id=r['id'],q=r['question'],gold=sorted(gold),refs=[r['answer'],*r['answer_aliases']]))
    print('sealed',n,len(selected),len(cases),digest(body),flush=True)
    # Cases are indexed by an independent hash order. No question is used in selecting records.
    assert 3_950_000<n<4_250_000
    return body,n,cases


def tokenize(text):
    return set(re.findall(r'\w{3,}',text.casefold()))


def rank_joint(q,hits,budget,weight,penalty):
    query=tokenize(q)
    docs=[tokenize(s) for s,_ in hits]
    titles=[tokenize(s.partition('\n')[0]) for s,_ in hits]
    idf={w:math.log1p(len(hits)/(1+sum(w in d for d in docs))) for w in query}
    selected=[]
    covered=set()
    allwords=set()
    while len(selected)<min(budget,len(hits)):
        def priority(i):
            residual=sum(idf[w] for w in (query&docs[i])-covered)/max(1,sum(idf.values()))
            overlap=len(docs[i]&allwords)/max(1,len(docs[i]))
            # Reward the strongest title-to-body link to already selected evidence.
            link=max((max(len(titles[i]&docs[j])/max(1,len(titles[i])),
                          len(titles[j]&docs[i])/max(1,len(titles[j]))) for j in selected),default=0.)
            return hits[i][1]+weight*(residual+.25*link)-penalty*overlap
        pick=max((i for i in range(len(hits)) if i not in selected),key=priority)
        selected.append(pick)
        covered.update(query&docs[pick])
        allwords.update(docs[pick])
    return [hits[i][0] for i in selected]


def collect():
    body,n,cases=prepare()
    with closing(LearnedPages(body)) as store,closing(BM25(body)) as bm,Path('results/musique_retrieval.jsonl').open('w') as f:
        for j,r in enumerate(cases):
            if j>=800:
                break
            gold=set(r['gold'])
            q=r['q']
            begin=time.perf_counter()
            hits=store.select(q)
            lookup=time.perf_counter()-begin
            out=dict(id=r['id'],question_hash=digest(q),actual=n,task=len(gold),source=digest(body) if j==0 else None,lookup_ms=lookup*1000,candidates=len(hits))
            for b in (4,6):
                methods={'linked':[s for s,_ in hits[:b]]}
                # Use the same stored document representation for every graph ranker.
                for a,p in ((1,0),(2,0),(4,0),(2,1),(4,2)):
                    methods[f'joint{a}_{p}']=rank_joint(q,hits,b,a,p)
                for name,selected in methods.items():
                    out[f'{name}_{b}']=[len(gold&set(selected)),int(gold<=set(selected))]
                if b==4:
                    terms=re.findall(r'\w{2,}',q.lower())
                    sql=' OR '.join('"'+s+'"' for s in dict.fromkeys(terms))
                    result=[s for s, in bm.db.execute('SELECT text FROM docs WHERE docs MATCH ? ORDER BY rank LIMIT 4',(sql,))]
                    out['bm_4']=[len(gold&set(result)),int(gold<=set(result))]
            out['ceiling']=int(gold<={s for s,_ in hits})
            print(json.dumps(out),file=f,flush=True)
            if j%100==0:print(j,flush=True)


def report():
    rows=[json.loads(line) for line in Path('results/musique_retrieval.jsonl').read_text().splitlines()]
    assert len(set(r['id'] for r in rows))==len(rows)
    dev,test=rows[:len(rows)//2],rows[len(rows)//2:]
    for budget in (4,6):
        keys=[k for k in rows[0] if k.endswith('_'+str(budget)) and k.startswith('joint')]
        best=max(keys,key=lambda k:sum(r[k][1] for r in dev))
        for group in (dev,test):
            print('budget',budget,'n',len(group),'locked joint setting',best)
            for name in ['linked_'+str(budget),best,*(['bm_4'] if budget==4 else [])]:
                print(name,sum(r[name][1] for r in group),sum(r[name][0] for r in group)/sum(r['task'] for r in group))
            print('candidate ceiling',sum(r['ceiling'] for r in group))


if __name__=='__main__':
    if '--run' in sys.argv:collect()
    report()

"""Frozen post-ingest QA cohort with passage and answer audits."""
import json,random,re,string,sys
from pathlib import Path
from statistics import mean
from shared_qa import corpus,sources,clean
from clean import digest
from reference import score
from doc_memory import BM25,render
from learned_pages import LearnedPages,ROOT,select_budget

METHODS = ['bm25','edge','seed','linked']
COUNT = 40
WEIGHTS = sum((ROOT/(s+'.npz')).stat().st_size for s in ('seed','linked'))


def reveal(chosen,dev=False,large=False,second=False):
    squad,hot = sources()
    used = {r['question_hash'] for s in ('shared','paragraph','learn','blind','holdout','offset')
            for r in map(json.loads,Path('results/unified_'+s+'.jsonl').read_text().splitlines())}
    if second:
        used.update(json.loads(line)['id'] for line in Path('results/page_scale.jsonl').read_text().splitlines())
        for s in ('pages','natural','cascade'):
            used.update(json.loads(line)['question_hash'] for line in Path('results/unified_'+s+'.jsonl').read_text().splitlines())
        used.update(Path('weights/excluded.txt').read_text().splitlines())
    def fresh(q):
        if any(digest(prefix+q) in used for prefix in ('','Question: ')):
            return False
        used.add(digest(q))
        return True
    single,multi = [],[]
    for d in squad:
        for p in d['paragraphs']:
            doc = clean(d['title'].replace('_',' '))+'\n'+clean(p['context'])
            for q in p['qas']:
                if q['answers'] and fresh(q['question']):
                    single.append((q['question'],[a['text'] for a in q['answers']],{doc}))
    for d in hot:
        docs = {t:(clean(t),clean(''.join(ss))) for t,ss in d['context']}
        support = {docs.get(t) for t,_ in d['supporting_facts']}
        if support and support<=chosen and fresh(d['question']):
            multi.append((d['question'],[d['answer']],{'\n'.join(s) for s in support}))
    rng = random.Random(2394023 if second else 20261222)
    rng.shuffle(single)
    rng.shuffle(multi)
    group = slice(COUNT,COUNT+200) if dev else slice(COUNT)
    if large:
        group = slice(COUNT+200,COUNT+1200)
    if second:
        group = slice(120)
    return [case for pair in zip(single[group],multi[group]) for case in pair]


def normalize(s):
    s = s.lower().translate(str.maketrans('','',string.punctuation))
    return clean(re.sub(r'\b(a|an|the)\b',' ',s))


def rank(store,q,method):
    if method=='bm25':
        return store.rank(q)
    if method=='edge':
        return store.rank(q,True)
    return select_budget(store.select(q,method!='seed'),method in ('adaptive','examples'))


def metrics(answer,refs):
    return dict(score=score('qa',answer,refs),em=int(normalize(answer) in map(normalize,refs)))


SECOND = ['bm25','linked','adaptive','examples']


def demo(model):
    return model.ids(
        'Ivo directed Drift. Ivo grew up in Lima.\nWhere did the director of Drift grow up?<turn|>\n<|turn>model\nLima<turn|>\n<|turn>user\n'
        'Rina is a pilot. Wes flies for an airline.\nDo Wes and Rina share a profession?<turn|>\n<|turn>model\nyes<turn|>\n<|turn>user\n'
        'The first edition sold 250 copies in May.\nHow many copies were sold?<turn|>\n<|turn>model\n250<turn|>\n<|turn>user\n')


def evaluate(model,budget=False,second=False):
    from contextlib import ExitStack
    import torch
    from hybrid import branch,retained
    from reuse import clock,feed
    from memory_prompt import direct_head
    with torch.inference_mode():
        body,n,chosen = corpus(model,44183591) if second else corpus(model)
        sha = digest(body)
        head = direct_head(model)
        directive = model.ids('Use the excerpts to answer the final question. Give the shortest complete answer in the original wording. Preserve names and numbers.\n')
        prefix = model.cache(full=True)
        start = clock()
        feed(model,prefix,head)
        overhead = clock()-start
        if second:
            extra = branch(prefix)
            start = clock()
            feed(model,extra,demo(model))
            demo_cost = clock()-start
        stores = {}
        for name,cls in [('bm25',BM25),('pages',LearnedPages)]:
            start = clock()
            store = cls(body)
            stores[name] = store,clock()-start+overhead
            print('sealed',name,store.disk,flush=True)
        methods = SECOND if second else ['linked','adaptive'] if budget else METHODS
        output = 'budget' if budget else 'pages'
        with ExitStack() as stack:
            outputs = {s:stack.enter_context(open('/kaggle/working/'+s+'.jsonl','x'))
                       for s in (SECOND if second else [output])}
            cases = reveal(chosen,second=second)
            if second:
                assert len(cases)==240
            for i,(q,refs,gold) in enumerate(cases):
                tail = model.ids('\n'+q+'<turn|>\n<|turn>model\n')
                k = (i//2 if second else i)%len(methods)
                for method in methods[k:]+methods[:k]:
                    store,setup = stores['bm25' if method=='bm25' else 'pages']
                    frozen = extra if method=='examples' else prefix
                    if method=='examples':
                        setup += demo_cost
                    before = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    start = clock()
                    cache = branch(frozen)
                    hits = rank(store,q,method)
                    ids = render(model,hits)
                    lookup = clock()-start
                    feed(model,cache,directive+ids)
                    answer = model.generate(cache,tail,64)
                    total = clock()-start
                    r = dict(task='hotpot' if i%2 else 'squad',index=i,method=method,source=sha,actual=n,
                             question_hash=digest(q),support=int(gold<=set(hits)),answer=answer,
                             setup=setup,lookup=lookup,total=total,disk=store.disk+(WEIGHTS if method in ('seed','linked','adaptive','examples') else 0),
                             resident=retained(frozen),active=retained(cache),evidence=len(ids),
                             peak_delta=torch.cuda.max_memory_allocated()-before,**metrics(answer,refs))
                    print(json.dumps(r),file=outputs[method if second else output],flush=True)
                    if not second or i%10==0:
                        print(i,method,r['score'],flush=True)
                    del cache
        for store,_ in stores.values():
            store.close()


def audit(path=None):
    from support_check import Tokens
    second = path=='second'
    cache = Path('runs/secondcache.json' if second else 'runs/pagecache.json')
    if cache.exists():
        body,n,c = json.loads(cache.read_text())
        chosen = set(map(tuple,c))
    else:
        body,n,chosen = corpus(Tokens(),44183591) if second else corpus(Tokens())
    sha = digest(body)
    pages,bm25 = LearnedPages(body),BM25(body)
    cases = reveal(chosen,dev=not path,second=second)
    print(n,len(cases),pages.disk,bm25.disk,flush=True)
    methods = SECOND if second else ['linked','adaptive'] if path and 'budget' in str(path) else METHODS
    if path:
        files = [Path('results',f'second_{m}.jsonl') for m in SECOND] if second else [Path(path)]
        rows = [json.loads(line) for p in files for line in p.read_text(encoding='utf8').splitlines()]
        data = {(r['method'],r['index']):r for r in rows}
        assert len(rows)==len(data)==len(cases)*len(methods)
    for method in methods:
        support = []
        for i,(q,refs,gold) in enumerate(cases):
            hits = rank(bm25 if method=='bm25' else pages,q,method)
            support.append(int(gold<=set(hits)))
            if path:
                r = data[method,i]
                assert r['task']==('hotpot' if i%2 else 'squad')
                assert r['source']==sha and r['actual']==n and r['question_hash']==digest(q)
                assert r['support']==support[-1] and r['evidence']==len(render(Tokens(),hits))
                assert all(r[k]==v for k,v in metrics(r['answer'],refs).items())
        print(method,sum(support[::2]),sum(support[1::2]),flush=True)
        if path:
            for offset in (0,1):
                arm = [data[method,i] for i in range(offset,len(cases),2)]
                print(offset,[round(mean(r[k] for r in arm),5) for k in ('score','em','lookup','total','evidence')])
    bm25.close()
    pages.close()


if __name__=='__main__':
    audit(*sys.argv[1:])

"""Portable catalog corruption pilot. Scoring and BM25 require Python stdlib only."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sqlite3
from statistics import mean

CONDITIONS = ('clean','missing','half','shuffled')


def digest(text):
    return sha256(text.encode()).hexdigest()


def read(path):
    with path.open(encoding='utf8') as f:
        yield from map(json.loads,f)


def save(path,rows):
    with path.open('x',encoding='utf8',newline='\n') as f:
        for row in rows:
            print(json.dumps(row,ensure_ascii=False),file=f)


def export(root,pairs,cases):
    """Scorer keys point to stable record positions, independent of title changes."""
    root.mkdir(parents=True,exist_ok=False)
    (root/'judge').mkdir()
    labels = [t for t,_ in pairs]
    ids = {pair:i for i,pair in enumerate(pairs)}
    if len(ids)!=len(pairs):
        raise ValueError('Expected unique (title, body) pairs')
    save(root/'records.jsonl',({'id':i,'text':text} for i,(_,text) in enumerate(pairs)))
    order = list(range(len(pairs)))
    random.Random(892517).shuffle(order)
    for name in CONDITIONS:
        titles = labels.copy() if name!='missing' else ['']*len(labels)
        subset = order[:len(order)//2] if name=='half' else order if name=='shuffled' else []
        for i,j in zip(subset,subset[1:]+subset[:1]):
            titles[i] = labels[j]
        save(root/(name+'.jsonl'),({'id':i,'title':s} for i,s in enumerate(titles)))
    queries,answers = [],[]
    for i,(q,_,gold) in enumerate(cases):
        queries.append({'qid':digest(q),'question':q})
        answers.append({'qid':digest(q),'task':'hotpot' if i%2 else 'squad',
                        'support':sorted(ids[tuple(doc.split('\n',1))] for doc in gold)})
    save(root/'questions.jsonl',queries)
    save(root/'judge/keys.jsonl',answers)
    manifest = {p.relative_to(root).as_posix():sha256(p.read_bytes()).hexdigest()
                for p in sorted(root.rglob('*.jsonl'))}
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2))


def build(root):
    from page_trial import reveal,corpus
    from support_check import Tokens
    from unified import paragraphs
    cache = Path('runs/secondcache.json')
    if cache.exists():
        body,n,c = json.loads(cache.read_text())
        chosen = set(map(tuple,c))
    else:
        body,n,chosen = corpus(Tokens(),44183591)
    if digest(body)!='a443ee92dbdbd21f7b7f483978e48cd37f9f4f2624ff60c38251ea2b25b7172b':
        raise ValueError('Unexpected source digest')
    pairs = [tuple(p.split('\n',2)[1:]) for p in paragraphs(body) if p.strip()]
    if set(pairs)!=chosen:
        raise ValueError('Inconsistent collection')
    export(root,pairs,reveal(chosen,second=True))


def bm25(root,condition):
    with closing(sqlite3.connect('')) as db:
        db.execute('CREATE VIRTUAL TABLE docs USING fts5(label,body)')
        records = read(root/'records.jsonl')
        titles = read(root/(condition+'.jsonl'))
        for doc,title in zip(records,titles,strict=True):
            if doc['id']!=title['id']:
                raise ValueError('Directory does not align')
            db.execute('INSERT INTO docs(rowid,label,body) VALUES(?,?,?)',
                       (doc['id']+1,title['title'],doc['text']))
        db.commit()
        db.execute('PRAGMA query_only=on')
        for q in read(root/'questions.jsonl'):
            words = list(dict.fromkeys(re.findall(r'\w{2,}',q['question'].lower())))[:64]
            expr = ' OR '.join('"'+w+'"' for w in words)
            hits = [r[0]-1 for r in db.execute('SELECT rowid FROM docs WHERE docs MATCH ? ORDER BY rank LIMIT 3',
                                               (expr,))] if words else []
            yield dict(qid=q['qid'],condition=condition,hits=hits)


def linked(root,condition,repair):
    from catalog import bind
    from doc_memory import ParagraphMemory
    from learned_pages import Evidence,Trees
    def records():
        for i,(d,t) in enumerate(zip(read(root/'records.jsonl'),read(root/(condition+'.jsonl')),strict=True)):
            if d['id']!=i or t['id']!=i:
                raise ValueError('Unaligned directory')
            title,body = t['title'],d['text']
            yield bind(title,body) if repair else title+'\n'+body if title else body
    # Preserve every input ID, even when two paragraphs have the same body.
    index = ParagraphMemory(records())
    first,second = Trees('seed'),Trees('linked')
    try:
        for q in read(root/'questions.jsonl'):
            e = Evidence(index,q['question'])
            ids,x = e.expand(first)
            scores = second(x) if x else []
            hits = [i for _,i in sorted(zip(scores,ids),reverse=True)[:3]]
            yield dict(qid=q['qid'],condition=condition,hits=hits)
    finally:
        index.close()


def score(root,path):
    for filename,h in json.loads((root/'manifest.json').read_text()).items():
        if sha256((root/filename).read_bytes()).hexdigest()!=h:
            raise ValueError('Corpus changed: '+filename)
    keys = {x['qid']:x for x in read(root/'judge/keys.jsonl')}
    ids = {x['id'] for x in read(root/'records.jsonl')}
    results = {}
    for r in read(path):
        q,c,hits = r['qid'],r['condition'],r['hits']
        if q not in keys or c not in CONDITIONS or (q,c) in results:
            raise ValueError('Unknown or repeated query-condition pair')
        if (not isinstance(hits,list) or len(hits)>3 or
            any(type(i)!=int or i not in ids for i in hits) or len(set(hits))!=len(hits)):
            raise ValueError('Supply zero to three distinct record IDs')
        results[q,c] = int(set(keys[q]['support'])<=set(hits))
    if len(results)!=len(keys)*len(CONDITIONS):
        raise ValueError('Incomplete submission')
    summary = {}
    for task in sorted({k['task'] for k in keys.values()}):
        qs = [q for q in keys if keys[q]['task']==task]
        summary[task] = {c:mean(results[q,c] for q in qs) for c in CONDITIONS}
        summary[task]['all_conditions'] = mean(min(results[q,c] for c in CONDITIONS) for q in qs)
        summary[task]['lost_to_shuffle'] = sum(results[q,'clean']>results[q,'shuffled'] for q in qs)
        summary[task]['gained_from_shuffle'] = sum(results[q,'clean']<results[q,'shuffled'] for q in qs)
    return summary


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('build','bm25','linked','repair','score'))
    parser.add_argument('root',type=Path)
    parser.add_argument('predictions',type=Path,nargs='?')
    args = parser.parse_args()
    if args.action=='build':
        build(args.root)
    else:
        if not args.predictions:
            parser.error('Specify a predictions file')
        if args.action=='bm25':
            save(args.predictions,(row for c in CONDITIONS for row in bm25(args.root,c)))
        elif args.action in ('linked','repair'):
            save(args.predictions,(row for c in CONDITIONS for row in linked(args.root,c,args.action=='repair')))
        print(json.dumps(score(args.root,args.predictions),indent=2))

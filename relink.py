"""Reattach a bag of orphaned titles to records using only corpus-level evidence."""
from collections import Counter,defaultdict
import json,random,re,sys,time
from pathlib import Path
from catalog import lead
from learned_pages import terms,LearnedPages,model_bytes
from page_trial import digest,rank,reveal,corpus
from support_check import Tokens
from unified import paragraphs


def reconnect(labels,texts,unique=True):
    counts = Counter(labels)
    table = defaultdict(list)
    for title in sorted(counts):
        key = tuple(terms(title))
        if not key:
            continue
        table[key].append((title,0))
        short = tuple(terms(re.split(r'\s+\(',title,maxsplit=1)[0]))
        if short and short!=key:
            table[short].append((title,2))
    candidates = []
    for i,text in enumerate(texts):
        prefix = terms(text[:320])
        for start in range(min(len(prefix),16)):
            for end in range(start+1,min(start+11,len(prefix)+1)):
                key = tuple(prefix[start:end])
                if key not in table or len(key)==1 and len(key[0])<3:
                    continue
                for title,penalty in table[key]:
                    score = 10*(start==0)+2*len(key)-start*.5-penalty
                    if score>=3:
                        candidates.append((-score,i,title))
    assigned = {}
    for _,i,title in sorted(candidates):
        if i in assigned or unique and not counts[title]:
            continue
        assigned[i] = title
        counts[title] -= 1
    return assigned


def trial(second):
    path = Path('runs/secondcache.json' if second else 'runs/pagecache.json')
    if path.exists():
        body,n,c = json.loads(path.read_text())
        chosen = set(map(tuple,c))
    else:
        body,n,chosen = corpus(Tokens(),44183591 if second else 578613)
    records = [p.split('\n',2)[1:] for p in paragraphs(body) if p.strip()]
    titles,texts = [list(a) for a in zip(*records)]
    labels = titles.copy()
    random.Random(89356).shuffle(labels)
    rows = {}
    for method in ('capacity','free'):
        start = time.perf_counter()
        assigned = reconnect(labels,texts,unique=method=='capacity')
        elapsed = time.perf_counter()-start
        # The true alignment is inspected only after matching.
        correct = sum(title==titles[i] for i,title in assigned.items())
        docs = [assigned[i]+'\n'+text if i in assigned else lead(text) for i,text in enumerate(texts)]
        index = LearnedPages('\n\n'.join(docs))
        stats = dict(method=method,n=len(texts),assigned=len(assigned),correct=correct,
                     linking_s=elapsed,index_bytes=index.disk+model_bytes())
        print(stats,flush=True)
        yield stats
        for i,(q,_,gold) in enumerate(reveal(chosen,large=not second,second=second)):
            needed = {d.partition('\n')[2] for d in gold}
            hits = {s.rpartition('\n')[2] for s in rank(index,q,'linked')}
            rows.setdefault(digest(q),dict(task='hotpot' if i%2 else 'squad'))[method] = int(needed<=hits)
        index.close()
    for key,row in rows.items():
        yield dict(id=key,**row)


def report(path,second):
    records = list(map(json.loads,path.read_text().splitlines()))
    base = list(map(json.loads,Path('results','mixed_catalog.jsonl' if second else 'lead.jsonl').read_text().splitlines()))
    assert [r['id'] for r in records[2:]]==[r['id'] for r in base]
    for t in ('squad','hotpot'):
        pairs = [(r,b['bind100' if second else 'lead']) for r,b in zip(records[2:],base) if r['task']==t]
        print(t,len(pairs),[sum(r[k] for r,b in pairs) for k in ('capacity','free')],sum(b for r,b in pairs),
              'wins/losses',sum(r['capacity']>b for r,b in pairs),sum(r['capacity']<b for r,b in pairs))


if __name__=='__main__':
    for second in (True,False):
        path = Path('results/relink_second.jsonl' if second else 'results/relink_first.jsonl')
        if '--run' in sys.argv:
            with path.open('x') as f:
                for row in trial(second):
                    print(json.dumps(row),file=f,flush=True)
        report(path,second)

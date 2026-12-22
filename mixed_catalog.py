"""Apply one training-free label policy at three corruption rates on corpus two."""
from pathlib import Path
import json,random,sys
from learned_pages import LearnedPages
from page_trial import digest,rank,reveal,corpus
from support_check import Tokens
from unified import paragraphs


from catalog import bind


def run():
    path = Path('runs/secondcache.json')
    if path.exists():
        body,n,c = json.loads(path.read_text())
        chosen = set(map(tuple,c))
    else:
        body,n,chosen = corpus(Tokens(),44183591)
    pairs = [p.split('\n',2)[1:] for p in paragraphs(body) if p.strip()]
    rng = random.Random(892517)
    order = list(range(len(pairs)))
    rng.shuffle(order)
    rows = {}
    for rate in (0,50,100):
        labels = [s for s,_ in pairs]
        subset = order[:len(order)*rate//100]
        for i,j in zip(subset,subset[1:]+subset[:1]):
            labels[i] = pairs[j][0]
        for method in ('trust','bind'):
            records = [bind(t,b) if method=='bind' else t+'\n'+b for t,(_,b) in zip(labels,pairs)]
            name = method+str(rate)
            index = LearnedPages('\n\n'.join(records))
            print(name,index.disk,flush=True)
            for q,_,gold in reveal(chosen,second=True):
                needed = {d.partition('\n')[2] for d in gold}
                hits = {s.rpartition('\n')[2] for s in rank(index,q,'linked')}
                rows.setdefault(digest(q),{})[name] = int(needed<=hits)
            index.close()
    with open('results/mixed_catalog.jsonl','x') as out:
        for i,(key,values) in enumerate(rows.items()):
            print(json.dumps(dict(values,id=key,task='hotpot' if i%2 else 'squad')),file=out)


def report():
    data = list(map(json.loads,open('results/mixed_catalog.jsonl')))
    assert len(data)==len({r['id'] for r in data})==240
    for t in ('squad','hotpot'):
        arm = [r for r in data if r['task']==t]
        for suffix in ('0','50','100'):
            diffs = [r['bind'+suffix]-r['trust'+suffix] for r in arm]
            print(t,suffix,[sum(r[m+suffix] for r in arm) for m in ('trust','bind')],diffs.count(1),diffs.count(-1))


if __name__=='__main__':
    if '--run' in sys.argv:
        run()
    report()

"""Corrupt only the directory, then try to rebuild it from each unlabeled record."""
from pathlib import Path
import random,json,sys,re
from statistics import mean
from page_trial import reveal,rank,LearnedPages,digest,corpus
from support_check import Tokens
from unified import paragraphs
from catalog import label_records
from learned_pages import ROOT,model_bytes


from catalog import lead


def trial(baseline=False):
    cache = Path('runs/pagecache.json')
    if cache.exists():
        body,n,c = json.loads(cache.read_text())
        chosen = set(map(tuple,c))
    else:
        body,n,chosen = corpus(Tokens())
    docs = [p.split('\n',2)[1:] for p in paragraphs(body) if p.strip()]
    titles,texts = map(list,zip(*docs))
    shuffled = titles.copy()
    random.Random(49031).shuffle(shuffled)
    stores = {}
    arms = [('lead',map(lead,texts))] if baseline else [
        ('shuffle',(s+'\n'+b for s,b in zip(shuffled,texts))),('repair',label_records(texts))]
    for name,raw in arms:
        stores[name] = LearnedPages('\n\n'.join(raw))
        size = stores[name].disk+model_bytes()+(ROOT/'catalog.npz').stat().st_size*(name=='repair')
        print(name,size,flush=True)
    cases = reveal(chosen,large=True)
    with open('results/lead.jsonl' if baseline else 'results/organization.jsonl','x') as f:
        for i,(q,_,gold) in enumerate(cases):
            needed = {doc.partition('\n')[2] for doc in gold}
            r = dict(id=digest(q),task='hotpot' if i%2 else 'squad')
            for name,store in stores.items():
                hits = rank(store,q,'linked')
                r[name] = int(needed<={h.rpartition('\n')[2] for h in hits})
            print(json.dumps(r),file=f)
            if i%250==249:
                print(i+1,flush=True)
    for store in stores.values():
        store.close()


def report():
    src,none,other = [list(map(json.loads,open('results/'+s+'.jsonl'))) for s in ('page_scale','untitled','organization')]
    assert len(src)==len(none)==len(other)==2000
    data = []
    control = list(map(json.loads,open('results/lead.jsonl')))
    assert len(control)==2000
    for a,b,c in zip(src,none,other):
        assert a['id']==b['id']==c['id'] and a['task']==b['task']==c['task']
        d = control[len(data)]
        assert d['id']==a['id']
        data.append(dict(c,clean=a['linked']['all'],missing=b['linked'],lead=d['lead']))
    for t in ('squad','hotpot'):
        arm = [r for r in data if r['task']==t]
        print(t,{m:mean(r[m] for r in arm) for m in ('clean','missing','shuffle','repair','lead')})
        print('paired repair wins/losses vs missing',sum(r['repair']>r['missing'] for r in arm),
              sum(r['repair']<r['missing'] for r in arm))
        print('successful in all four',sum(all(r[m] for m in ('clean','missing','shuffle','repair')) for r in arm))
        print('repair vs lead',sum(r['repair']>r['lead'] for r in arm),sum(r['repair']<r['lead'] for r in arm))


if __name__=='__main__':
    if '--run' in sys.argv:
        trial()
        trial(True)
    elif '--lead' in sys.argv:
        trial(True)
    report()

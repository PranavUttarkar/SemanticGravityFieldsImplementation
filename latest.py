"""One-slot recommendation. Estimate the probability that no later match supersedes a turn."""
import json,random,re
from contextlib import closing
import numpy as np
from doc_memory import BM25
from world_updates import dataset
from pathlib import Path


def pool(texts,q):
    with closing(BM25('')) as store:
        db = store.db
        db.execute('PRAGMA query_only=off')
        db.executemany('INSERT INTO docs VALUES(?)',((s,) for s in texts))
        words = list(dict.fromkeys(re.findall(r'\w{2,}',q.lower())))
        query = ' OR '.join('"'+w+'"' for w in words[:64])
        rows = list(db.execute('SELECT rowid,rank FROM docs WHERE docs MATCH ? ORDER BY rank LIMIT 12',(query,))) if query else []
    ids = np.array([j-1 for j,_ in rows],dtype=int)
    scores = np.array([-v for _,v in rows])
    if not len(ids):
        return ids,np.empty((0,5))
    rel = scores/max(scores[0],1e-6)
    x = np.stack([rel,rel**2,1/(1+np.arange(len(ids))),np.log1p(scores),
                  np.full(len(ids),np.log1p(scores[0]))],axis=1)
    return ids,x


def train():
    from sklearn.linear_model import LogisticRegression
    r = random.Random(2591)
    vocab = ['w'+str(i) for i in range(1800)]
    def noise(n):
        return r.choices(vocab[:40],k=n//3)+r.choices(vocab,k=n)
    X,y = [],[]
    for _ in range(900):
        cues = r.sample(vocab,r.randint(3,8))
        q = ' '.join(cues+noise(r.randint(1,5)))
        n = r.randint(65,180)
        good = set(r.sample(range(n),r.randint(1,4)))
        docs = []
        for i in range(n):
            count = r.randint(2,len(cues)) if i in good else r.choice([0,0,0,0,1,2])
            docs.append(' '.join(noise(r.randint(8,45))+r.sample(cues,count)))
        ids,x = pool(docs,q)
        X.extend(x)
        y.extend(int(i in good) for i in ids)
    net = LogisticRegression(max_iter=500).fit(X,y)
    return np.r_[net.intercept_,net.coef_[0]]


def last_probability(ids,p):
    later = ids[None,:]>ids[:,None]
    return p*np.prod(np.where(later,1-p[None,:],1),axis=1)


def choose(texts,q,w):
    ids,x = pool(texts,q)
    if not len(ids):
        return dict.fromkeys(('bm','recent','learned','last'),-1)
    p = 1/(1+np.exp(-w[0]-x@w[1:]))
    return dict(bm=ids[0],recent=max(ids[:3]),learned=ids[np.argmax(p)],
                last=ids[np.argmax(last_probability(ids,p))])


def test():
    w = train()
    Path('weights/latest.json').write_text(json.dumps(w.tolist()))
    with open('results/world_switch.jsonl','w') as f:
        for d in dataset():
            if d['question_id'].endswith('_abs'):
                continue
            turns = [(date,' '.join(t['content'].split()),bool(t.get('has_answer')))
                     for date,s in sorted(zip(d['haystack_dates'],d['haystack_sessions']),key=lambda z:z[0])
                     for t in s if t['role']=='user' and t['content'].strip()]
            dates = sorted({date for date,_,ok in turns if ok})
            if len(dates)!=2:
                continue
            cut = next(i for i,t in enumerate(turns) if t[0]==dates[1])
            texts = [s for _,s,_ in turns]
            before = choose(texts[:cut],d['question'],w)
            after = choose(texts,d['question'],w)
            row = dict(id=d['question_id'])
            def hit(i,date):
                return int(i>=0 and turns[i][2] and turns[i][0]==date)
            for k,i in before.items():
                a,b = hit(i,dates[0]),hit(after[k],dates[1])
                row[k] = dict(first=a,updated=b,switch=a*b,stale=hit(after[k],dates[0]))
            f.write(json.dumps(row)+'\n')


if __name__=='__main__':
    test()

"""Build training and evaluation matrices with a common label-free first pass."""
from contextlib import closing
import json, random, re, sys
from pathlib import Path
import numpy as np
from clean import digest
from doc_memory import ParagraphMemory
from fit_pages import corpus
from learned_pages import Evidence, LearnedPages
from page_trial import reveal


def anchors(rows):
    x = np.asarray(rows)
    return 3*x[:,14]+2*x[:,19]+1.5*x[:,7]+x[:,24]+x[:,17]


def synthetic(index, docs, count=1500):
    rng = random.Random(344)
    order = list(range(len(docs)))
    rng.shuffle(order)
    local, linked = [], []
    def cues(text, n):
        words = re.findall(r'\b[a-zA-Z]{5,}\b',text)
        return ' '.join(rng.sample(words,min(n,len(words))))
    for i in order:
        title,sep,body = docs[i].partition('\n')
        if not sep or not 4<=len(title)<=60:
            continue
        neighbors = sorted(j for j in Evidence(index,'').links(body[:600])
                           if j!=i and '\n' in docs[j] and docs[j].split('\n')[0] in body[:600])
        if not neighbors:
            continue
        j = rng.choice(neighbors)
        b = docs[j].split('\n')[1]
        n = rng.randint(2,5)
        stem = 'What '+cues(body,2)+' related to '+title+' involves '
        local.append((stem+cues(body,n)+'?',{docs[i]}))
        linked.append((stem+cues(b,n)+'?',{docs[i],docs[j]}))
        if len(local)==count:
            break
    return local,linked


def save(index, pairs, name):
    x,y,ends,ids,required,teacher = [],[],[0],[],[],[]
    for q,*_,gold in pairs:
        e = Evidence(index,q)
        candidates,features = e.expand(anchors)
        assert candidates
        x.extend(features)
        y.extend(int(e.doc(i) in gold) for i in candidates)
        ends.append(len(y))
        required.append(len(gold))
        ids.append(digest(q))
        if name in ('dev','test'):
            teacher.append(int(gold<={s for s,_ in index.select(q)[:3]}))
    np.savez('runs/bind_'+name,x=np.asarray(x,'f'),y=np.array(y),ends=ends,ids=ids,
             required=required,teacher=teacher)
    print(name,len(ids),len(y),flush=True)


if __name__=='__main__':
    Path('runs').mkdir(exist_ok=True)
    if sys.argv[1]=='train':
        docs,pairs = corpus()
        with closing(ParagraphMemory('\n\n'.join(docs))) as index:
            local,linked = synthetic(index,docs)
            print('synthetic pairs',len(local),flush=True)
            for name,items in [('real',pairs[:1024]),('local',local),('bridge',linked)]:
                save(index,items,name)
    else:
        if len(sys.argv)>2:
            body,n,chosen = json.loads(Path(sys.argv[2]).read_text(encoding='utf8'))
        else:
            from shared_qa import corpus as evaluation_corpus
            from support_check import Tokens
            body,n,chosen = evaluation_corpus(Tokens())
        assert n==4194386
        with closing(LearnedPages(body)) as index:
            for name in ['dev','test']:
                save(index,reveal(set(map(tuple,chosen)),dev=name=='dev',large=name=='test'),name)

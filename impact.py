"""Fit a synthetic term-relevance table, then compile at ingestion."""
from collections import Counter
from contextlib import closing
import json,math,re,sys,time,zlib
from array import array
import numpy as np
from world_ir import data,score
from doc_memory import BM25

WORD = re.compile(r'\w{2,}')


def learn(seed=794):
    # Synthetic token occurrences, conditional on a latent topic flag.
    rng = np.random.default_rng(seed)
    levels = np.arange(1,65)/16
    counts = np.zeros((2,64,2,16))
    for topic in (0,1):
        for j,length in enumerate(levels):
            bg = rng.gamma(.55,.35,50000)
            tf = rng.poisson(bg*length)
            if topic:
                tf += 1+rng.poisson(1.1*length**.45,len(bg))
            title = rng.random(len(bg)) < ((.21 if topic else 0)+.05*bg)
            np.add.at(counts[topic,j],(title.astype(int),np.minimum(15,tf+title)),1)
    odds = (counts[1]+1)/(counts[0]+1)
    # Relative to a missing term. Smooth extreme likelihood ratios.
    impact = np.log(odds.clip(.05,100))+3
    impact = np.maximum.accumulate(impact,axis=2)
    return impact/impact[15,0,1]


def code(word):
    return zlib.crc32(word.encode())


class Store:
    def __init__(self,texts):
        if len(texts)>65535:
            raise ValueError('Shard beyond 65535 documents')
        self.n = len(texts)
        self.blob = bytearray()
        starts = array('I',[0])
        rows = array('Q')
        lengths = []
        for i,s in enumerate(texts):
            self.blob.extend(zlib.compress(s.encode(),1))
            starts.append(len(self.blob))
            words = WORD.findall(s.lower())
            titles = set(WORD.findall(s.partition('\n')[0].lower()))
            lengths.append(len(words))
            rows.extend((code(w)<<24)|(i<<8)|((w in titles)<<4)|min(f,15)
                        for w,f in Counter(words).items())
        self.starts = starts
        a = np.frombuffer(rows,dtype=np.uint64)
        a.sort()
        keys = (a>>24).astype(np.uint32)
        ptr = np.r_[0,1+np.flatnonzero(keys[1:]!=keys[:-1]),len(a)].astype('i')
        self.keys,self.ptr = keys[ptr[:-1]],ptr
        self.ids = (a>>8).astype(np.uint16)
        relative = np.array(lengths)/max(1,np.mean(lengths))
        bins = np.clip(np.rint(relative*16),1,64).astype(int)-1
        f = (a&15).astype('f')
        sat = 2.2*f/(f+1.2*(.25+.75*relative[self.ids]))
        learned = learn()[bins[self.ids],(a>>4)&1,a&15]
        self.weights = {}
        for name,value in [('fixed',sat),('learned',learned),('blend',(sat+learned)/2)]:
            self.weights[name] = np.rint(96*value).clip(0,255).astype('B')
        self.size = len(self.blob)+4*len(starts)+self.keys.nbytes+ptr.nbytes+3*len(a)

    def rank(self,q,method,k=10):
        w = self.weights[method]
        scores = np.zeros(self.n,dtype='f')
        keys = np.array(sorted({code(s) for s in WORD.findall(q.lower())}),dtype=np.uint32)
        for x,j in zip(keys,np.searchsorted(self.keys,keys)):
            if j==len(self.keys) or self.keys[j]!=x:
                continue
            a,b = self.ptr[j:j+2]
            idf = max(1e-6,math.log((self.n-b+a+.5)/(b-a+.5)))
            scores[self.ids[a:b]] += w[a:b]*idf
        top = np.argpartition(-scores,min(k,self.n)-1)[:k]
        top = sorted((i for i in top if scores[i]>0),key=lambda i:(-scores[i],i))
        return [(i,zlib.decompress(self.blob[self.starts[i]:self.starts[i+1]]).decode()) for i in top]


def run(name):
    texts,ids,queries,gold = data(name)
    start = time.perf_counter()
    store = Store(texts)
    build = time.perf_counter()-start
    with closing(BM25('')) as bm,open('results/impact_'+name+'.jsonl','w') as f:
        start = time.perf_counter()
        bm.db.execute('PRAGMA query_only=off')
        bm.db.executemany('INSERT INTO docs VALUES(?)',((s,) for s in texts))
        bm.db.commit()
        bm_build = time.perf_counter()-start
        disk = bm.db.execute('PRAGMA page_count').fetchone()[0]*bm.db.execute('PRAGMA page_size').fetchone()[0]
        methods = ['bm','fixed','learned','blend']
        for j,(q,g) in enumerate(gold.items()):
            query = queries[q]['text']
            row = dict(id=q)
            if not j:
                row.update(size=store.size,build=build,bm_size=disk,bm_build=bm_build)
            for method in methods[j%4:]+methods[:j%4]:
                start = time.perf_counter()
                if method=='bm':
                    tokens = list(dict.fromkeys(WORD.findall(query.lower())))
                    sql = 'SELECT rowid,text FROM docs WHERE docs MATCH ? ORDER BY rank LIMIT 10'
                    hits = [(i-1,t) for i,t in bm.db.execute(sql,(' OR '.join('"'+w+'"' for w in tokens),))] if tokens else []
                else:
                    hits = store.rank(query,method)
                row[method+'_ms'] = round(1000*(time.perf_counter()-start),4)
                assert all(texts[i]==t for i,t in hits)
                row[method] = score([ids[i] for i,_ in hits],g)
            f.write(json.dumps(row)+'\n')
    print(name,len(gold),flush=True)


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)

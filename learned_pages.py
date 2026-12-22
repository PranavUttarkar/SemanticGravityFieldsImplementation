"""Two-stage learned evidence selection over compressed paragraph postings."""
from collections import Counter
import math
from pathlib import Path
import re
import numpy as np
from doc_memory import ParagraphMemory, title_key, titles, render
from packed import WORD
from unified import paragraphs

ROOT = Path(__file__).resolve().parent/'weights'


def model_bytes():
    return sum((ROOT/(s+'.npz')).stat().st_size for s in ('seed','linked'))


def select_budget(hits,adaptive=False):
    return [s for j,(s,v) in enumerate(hits[:3]) if not adaptive or j==0 or v>=-2.2]


def cascade_index(body,multiscale=False,check_titles=False):
    if isinstance(body,Path):
        # Stop probing once we know the file is a record collection.
        with body.open(encoding='utf8') as f:
            count = 0
            pending = ''
            while count<=64 and (block:=f.read(65536)):
                block = pending+block
                count += block.count('\n\n')
                pending = '\n' if (len(block)-len(block.rstrip('\n')))%2 else ''
        if count<=64:
            body = body.read_text(encoding='utf8')
    if isinstance(body,Path) or body.count('\n\n')>64:
        index = LearnedPages(body,check_titles=check_titles)
        if not index.n:
            index.close()
            raise ValueError('No usable records')
        index.disk += model_bytes()
        return index
    if not body.strip():
        raise ValueError('Empty source document')
    from unified import Unified
    return Unified(body,'multiscale' if multiscale else 'cascade')


def cascade_evidence(index,model,q,edge=False,adaptive=False):
    if isinstance(index,LearnedPages):
        if edge:
            hits = index.rank(q,True)
        else:
            hits = select_budget(index.select(q),adaptive)
        return model.ids('Use the excerpts to answer the final question. Give the shortest complete answer in the original wording. Preserve names and numbers.\n')+render(model,hits)
    evidence = index.retrieve(model,q)
    if index.small:
        evidence += model.ids('\nFollow each reference through to the end. When listing items include the starting item, all intermediate items and the last item in source order. Separate them with spaces.\n')
    return evidence


class Trees:
    """Evaluate compact numeric CART ensembles without the training runtime."""
    def __init__(self,name):
        with np.load(ROOT/(name+'.npz'),allow_pickle=False) as w:
            self.feature,self.cut,self.leaf,self.left,self.right = (w[k] for k in ('feature','cut','leaf','left','right'))
            self.offset = float(w['offset'].item())
            self.depth = int(w['depth'].item())

    def __call__(self,features):
        x = np.asarray(features,dtype=np.float32)
        row = np.arange(len(x))[:,None]
        tree = np.arange(len(self.feature))[None,:]
        node = np.zeros((len(x),len(self.feature)),dtype=np.int32)
        for _ in range(self.depth):
            k = tree,node
            node = np.where(x[row,self.feature[k]]<self.cut[k],self.left[k],self.right[k])
        return self.leaf[tree,node].sum(1)+self.offset


def clean_question(q):
    return re.sub(r'^\s*question\s*:\s*','',q,flags=re.I)


def terms(text):
    return re.findall(r'\w+',text.casefold())


def ngrams(ws,n):
    return set(zip(*(ws[j:] for j in range(n))))


def file_paragraphs(path):
    pending = ''
    with path.open(encoding='utf8') as f:
        while block:=f.read(65536):
            parts = (pending+block).split('\n\n')
            pending = parts.pop()
            yield from parts
    yield pending


def docs_from_text(body):
    """Normalize paragraph separators and remove repeated record numbering."""
    seen = set()
    records = file_paragraphs(body) if isinstance(body,Path) else paragraphs(body)
    for p in records:
        text = re.sub(r'^(?:[^\n]{1,30}\s+\d+:|Entry)\n','',p.strip())
        if not text or text in seen:
            continue
        seen.add(text)
        yield text.removeprefix('Entry\n')


class Evidence:
    def __init__(self,index,q,width=32):
        self.index = index
        self.pages = {}
        self.docs = {}
        self.q = clean_question(q)
        self.ws = terms(self.q)
        self.caps = {w.casefold() for w in re.findall(r'\w+',self.q)[1:] if w[0].isupper()}
        self.grams = [ngrams(self.ws,n) for n in (2,3,4)]
        self.qtext = ' '+' '.join(self.ws)+' '
        self.idf = {}
        base = np.zeros(index.n,dtype=np.float32)
        for term in sorted({m[0].lower() for m in WORD.finditer(self.q.encode())}):
            ids = index.candidates(term)
            if not len(ids):
                continue
            w = math.log1p(index.n/len(ids))
            self.idf[term.decode()] = w
            base[ids] += w
        self.total = max(1,sum(self.idf.values()))
        self.rare = max(self.idf.values(),default=1.)
        base /= .7+.3*index.lengths/max(1,index.lengths.mean())
        highest = np.argsort(-base,kind='stable')[:width]
        direct = self.links(self.q)
        self.direct = set(direct)
        self.ids = list(dict.fromkeys([int(i) for i in highest if base[i]>0]+list(direct)[:16]))
        self.raw = base
        self.top = max(1,float(base.max()))
        self.cache = {}

    def links(self,text):
        links = {}
        for key in sorted(set(titles(text))):
            ids = self.index.candidates(key)
            if 0<len(ids)<=12:
                for i in ids:
                    i = int(i)
                    title = self.doc(i).partition('\n')[0]
                    if title_key(title)==key:
                        links[i] = len(key.split())
        return links

    def doc(self,i):
        if i not in self.docs:
            p,slot = divmod(i,self.index.group)
            if p not in self.pages:
                self.pages[p] = self.index.page(p).split(b'\0')
            self.docs[i] = self.pages[p][slot].decode()
        return self.docs[i]

    def features(self,i):
        if i in self.cache:
            return self.cache[i]
        text = self.doc(i)
        title,sep,content = text.partition('\n')
        if not sep:
            title,content = '',title
        ws = terms(text)
        title_ws = terms(title)
        title_set = set(title_ws)
        cnt = Counter(ws)
        hit = sorted(cnt.keys() & self.idf.keys())
        weights = [self.idf[t] for t in hit]
        freq = sum(v*(2.2*cnt[t])/(cnt[t]+.45+.009*len(ws)) for t,v in zip(hit,weights))
        caps = self.caps & cnt.keys()
        title_hit = title_set & self.idf.keys()
        positions = [j for j,w in enumerate(ws) if w in self.idf]
        # Local concentration separates isolated mentions from coherent evidence.
        starts = {max(0,p-4) for p in positions}
        local = max((sum(self.idf.get(t,0) for t in sorted(set(ws[j:j+18]))) for j in starts),default=0.)
        coverage = sum(weights)/self.total
        feats = [len(ws),len(self.ws),len(hit),len(self.idf),len(title_ws),len(title_hit),
                 i in self.direct,bool(title_ws) and ' '+' '.join(title_ws)+' ' in self.qtext,
                 len(title_hit)/max(1,len(title_set)),len(caps),len(caps)/max(1,len(self.caps)),
                 len(title_set&self.caps),len(self.caps),sum(weights),coverage,
                 max(weights,default=0)/self.rare,freq/self.total,self.raw[i]/self.top,
                 min(positions,default=999),local/self.total,
                 sum(self.idf.get(t,0) for t in sorted(title_hit))/self.total,
                 sum(min(3,cnt[t]) for t in hit),len(set(self.ws)&cnt.keys())/max(1,len(set(self.ws)))]
        for n,grams in zip((2,3,4),self.grams):
            matches = ngrams(ws,n)&grams
            feats.extend([len(matches),len(matches)/max(1,len(grams)),len(ngrams(title_ws,n)&grams),
                          max((sum(self.idf.get(t,0) for t in g) for g in matches),default=0.)])
        self.cache[i] = feats
        return feats

    def initial(self):
        return [self.features(i) for i in self.ids]

    def expand(self,model):
        if not self.ids:
            return [],[]
        initial = self.initial()
        raw = model(initial)
        order = sorted(range(len(raw)),key=lambda i:-raw[i])
        seeds = [self.ids[j] for j in order[:3]]
        neighbors = [self.links(self.doc(i)[:600]) for i in seeds]
        ids = list(dict.fromkeys(self.ids+[i for ns in neighbors for i in ns]))[:80]
        logits = dict(zip(ids,model([self.features(i) for i in ids])))
        sets = {i:set(terms(self.doc(i))) for i in ids}
        result = []
        for i in ids:
            features = self.features(i)+[logits[i],logits[i]-max(raw),sum(i in n for n in neighbors)]
            for j in range(3):
                if j>=len(seeds):
                    features.extend([0]*10)
                    continue
                seed = seeds[j]
                residual = self.idf.keys()-sets[seed]
                gain = sum(self.idf[w] for w in sorted(residual&sets[i]))
                overlap = sets[i]&sets[seed]
                title = self.doc(i).partition('\n')[0]
                at = self.doc(seed).casefold().find(title.casefold())
                features.extend([seed==i,logits[seed],neighbors[j].get(i,0),gain/self.total,
                                 len(overlap),len(overlap)/max(1,len(sets[seed]|sets[i])),
                                 len(self.caps & (sets[i]-sets[seed])),at if at>=0 else 9999,
                                 len(self.grams[0]&ngrams(terms(title),2)),
                                 len((self.caps & sets[seed])-sets[i])])
            result.append(features)
        return ids,result


class LearnedPages(ParagraphMemory):
    def __init__(self,body,models=None,check_titles=False):
        records = docs_from_text(body)
        if check_titles:
            from catalog import bind
            records = (bind(*s.split('\n',1)) if '\n' in s else bind('',s) for s in records)
        super().__init__(records)
        self.first,self.second = models or (Trees('seed'),Trees('linked'))

    def select(self,q,linked=True,width=32):
        if not 1<=width<=64:
            raise ValueError('Candidate width must be between 1 and 64')
        evidence = Evidence(self,q,width)
        if linked:
            ids,x = evidence.expand(self.first)
            model = self.second
        else:
            ids,x = evidence.ids,evidence.initial()
            model = self.first
        scores = model(x) if ids else []
        self.reads = len(evidence.pages)
        self.reranked = len(ids)
        return [(evidence.doc(i),float(score)) for score,i in sorted(zip(scores,ids),reverse=True)]

    def retrieve(self,model,q,linked=True):
        hits = self.select(q,linked)
        return render(model,[text for text,_ in hits])

"""One query-independent compressed text store. No generator templates or task labels."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import itertools
import math
import re

import numpy as np
from packed import Packed,WORD
from stream_select import blocks


class Ranker:
    def __init__(self):
        from setup_data import download
        from tokenizers import Tokenizer
        import onnxruntime as ort
        base = ('https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2/resolve/'
                '233902d25c440f23af6f7d6e94d2946bac0bee0a/')
        for name,path,checksum in (
            ('tokenizer.json','.models/rank.json','d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66'),
            ('onnx/model_quint8_avx2.onnx','.models/rank.onnx','c80a8b34256ea453093d612e3ac48d3d965a0c0a48c7906709af8b8e28461bf9')):
            download(base+name,path)
            if sha256(Path(path).read_bytes()).hexdigest()!=checksum:
                raise ValueError(path)
        self.tok = Tokenizer.from_file('.models/rank.json')
        self.tok.enable_truncation(max_length=256)
        self.tok.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession('.models/rank.onnx',options,providers=['CPUExecutionProvider'])

    def __call__(self,q,texts):
        scores = []
        for i in range(0,len(texts),8):
            batch = self.tok.encode_batch([(q,t) for t in texts[i:i+8]])
            feed = {k:np.array([getattr(b,a) for b in batch],dtype=np.int64)
                    for k,a in [('input_ids','ids'),('attention_mask','attention_mask'),('token_type_ids','type_ids')]}
            scores.extend(self.session.run(None,feed)[0].ravel().tolist())
        return scores


def paragraphs(text):
    pos = 0
    for m in re.finditer('\n\n',text):
        yield text[pos:m.start()]
        pos = m.end()
    yield text[pos:]


def normalize(text):
    # The equivalent of a whitespace split and join, with bounded staging.
    pending = ''
    for pos in range(0,len(text),16384):
        part = text[pos:pos+16384]
        if pending.endswith(' '):
            part = part.lstrip()
        pending += re.sub(r'\s+',' ',part)
        if not pos:
            pending = pending.lstrip()
        while len(pending)>1201:
            yield pending[:1200]
            pending = pending[1000:]
    pending = pending.rstrip()
    if len(pending)>1200:
        yield pending[:1200]
        pending = pending[1000:]
    if pending:
        yield pending


def passages(text):
    # Keep headings with their paragraphs. Overlap long uninterrupted text.
    seen = set()
    for para in paragraphs(text):
        for s in normalize(para):
            h = sha256(s.encode()).digest()[:12]
            if h not in seen:
                seen.add(h)
                yield s


class Source:
    """Read bounded lines without copying a large string into StringIO."""
    def __init__(self,text):
        self.text = text
        self.pos = 0

    def seek(self,pos):
        self.pos = pos

    def readline(self,n):
        start = self.pos
        self.pos = self.text.find('\n',start,start+n)+1 or min(len(self.text),start+n)
        return self.text[start:self.pos]


def separated(lines):
    for i,line in enumerate(lines):
        if i:
            yield '\n'
        yield line


def words(s):
    return {m[0].lower() for m in WORD.finditer(s.encode())}


class Unified:
    def __init__(self,body,learn=False):
        self.header = body[:128]
        self.view = ''
        self.learn = learn
        self.titles = False
        self.small = ''
        self.layout = 'lines'
        if body.count('\n\n')>64:
            # Drop duplicate paragraph bodies, preserving any short leading title.
            paras = {}
            for p in paragraphs(body):
                parts = p.strip().splitlines()
                if not parts:
                    continue
                part = '\n'.join(parts[1:] if len(parts)>1 and len(parts[0])<40 else parts)
                paras.setdefault(part,part)
            if learn:
                self.titles = sum(0<len(p.partition('\n')[0])<64 and '\n' in p for p in paras)>len(paras)/2
            if self.titles:
                text = separated(self.key(p.partition('\n')[0])+' '+s
                                 for p in paras for s in passages(p))
            else:
                text = '\n'.join(passages('\n\n'.join(paras)))
            self.layout = 'prose'
        else:
            text = ''.join(blocks(Source(body)))
            if len(text)>2500 and re.search(r'[^\n]{2400}',text):
                if learn:
                    from fast_memory import sample,quantized,fit_predict
                    if learn=='multiscale':
                        from timescale import read
                        self.view = read(text)
                    else:
                        self.view = sample(text,fit=quantized if learn=='compact' else fit_predict,
                                           shuffle=learn=='compact')
                text = separated(passages(text))
                self.layout = 'stream'
        if not isinstance(text,str):
            prefix = []
            length = 0
            for chunk in text:
                prefix.append(chunk)
                length += len(chunk)
                if length>2400:
                    break
            text = itertools.chain(prefix,text) if length>2400 else ''.join(prefix)
        if isinstance(text,str) and len(text)<=2400:
            self.small = text
        self.coverage = learn=='coverage' and self.layout=='prose'
        self.store = Packed(text,retain_common=self.coverage,precise=learn in ('cascade','multiscale'))
        self.disk = self.store.disk
        self.n = self.store.n
        self.bytes = len(self.header.encode())+len(self.small.encode())+len(self.view.encode())

    @staticmethod
    def key(title):
        return 't'+sha256(' '.join(re.findall(r'\w+',title.lower())).encode()).hexdigest()[:16]

    def follow(self,text):
        if not self.titles:
            return []
        ws = re.findall(r'\w+',text)
        result = []
        for i,w in enumerate(ws):
            if not w[0].isupper():
                continue
            for n in range(min(6,len(ws)-i),0,-1):
                if n==1 and len(w)<6:
                    continue
                key = self.key(' '.join(ws[i:i+n])).encode()
                for page in self.store.candidates(key):
                    self.reads += 1
                    for line in self.store.page(int(page)).splitlines():
                        if line.startswith(key+b' '):
                            result.append(line[18:].decode(errors='replace'))
        return list(dict.fromkeys(result))

    def close(self):
        self.store.close()

    def search(self,terms,limit=72,phrases=()):
        pages = defaultdict(float)
        weights = {}
        for term in sorted(terms):
            ids = self.store.candidates(term)
            if not len(ids) or self.coverage and len(ids)>.8*self.n:
                continue
            weight = math.log1p(self.n/len(ids))
            weights[term] = weight
            for p in ids:
                pages[int(p)] += weight
        scores = {}
        for p in sorted(pages,key=pages.get,reverse=True)[:limit]:
            self.reads += 1
            for line in self.store.page(p).decode(errors='replace').splitlines():
                if self.titles:
                    line = line[18:]
                w = words(line)
                if w & weights.keys():
                    normalized = ' '.join(re.findall(r'\w+',line.lower()))
                    bonus = sum(1+int(f in normalized[:110]) for f in phrases if f in normalized)
                    scores[line] = sum(weights[x] for x in sorted(w & weights.keys()))+6*bonus
        return sorted(scores,key=scores.get,reverse=True)

    def retrieve(self,model,q,ranker=None,budget=896,fast=False):
        self.reads = self.reranked = 0
        if self.small:
            return model.ids(self.small)[:budget]
        if self.layout=='lines':
            result = self.store.retrieve(model,q,depth=2,budget=min(448,budget))
            self.reads = self.store.reads
            return result
        original = words(q)
        if self.layout=='stream':
            # Center short windows on rare query terms, otherwise sample raw text.
            result = model.ids(self.header+'\n')
            terms = sorted((len(self.store.candidates(t)),t) for t in original-words(self.header))
            seen = set()
            for count,t in terms:
                if not 0<count<=8:
                    continue
                if self.view and len(t)<9:
                    continue
                for p in self.store.candidates(t):
                    self.reads += 1
                    page = self.store.page(int(p))
                    for m in re.finditer(rb'\b'+re.escape(t)+rb'\b',page.lower()):
                        before,after = (96,140) if self.learn=='compact' else (170,220)
                        span = page[max(0,m.start()-before):m.end()+after].decode(errors='ignore')
                        if q.lower() in span.lower() or span in seen:
                            continue
                        seen.add(span)
                        result.extend(model.ids(span+'\n'))
                        if len(result)>=budget:
                            return result[:budget]
            if seen:
                return result
            if self.view:
                return model.ids(self.header+'\n'+self.view)[:budget]
            original = set()
        def pairs(text):
            ws = re.findall(r'\w+',text.lower())
            return {a+' '+b for a,b in zip(ws,ws[1:]) if len(a)+len(b)>5}
        phrases = pairs(q)
        anchors = self.follow(q)
        hits = list(dict.fromkeys(anchors+self.search(original,phrases=phrases)))[:24]
        if fast and hits:
            # Use title edges from the first two hits, weighting the original
            # question and a link from more than one passage independently.
            seeds = hits[:2]
            neighbors = [self.follow(s[:290]) for s in seeds]
            choices = list(dict.fromkeys(hits+sum(neighbors,[])))
            def strength(s):
                overlap = words(s)&original
                lexical = sum(math.log1p(self.n/(1+len(self.store.candidates(w)))) for w in sorted(overlap))
                rank = 18/(1+hits.index(s)) if s in hits else 0
                edges = sum(1/(1+.2*ns.index(s)) for ns in neighbors if s in ns)
                return rank+lexical*.35+18*edges+25*(s in anchors)
            chosen = sorted(choices,key=strength,reverse=True)[:3]
            out = []
            for s in chosen:
                out.extend(model.ids(s+'\n\n')[:180])
            return out[:budget]
        if not hits:
            # Distributed, deterministic raw passages for global evidence.
            result = model.ids(self.header+'\n')
            for p in np.linspace(0,self.n-1,8,dtype=int):
                self.reads += 1
                result.extend(model.ids(self.store.page(int(p))[:640].decode(errors='replace'))[:budget//8])
            return result[:budget]
        if ranker is not None:
            scores = dict(zip(hits,ranker(q,hits)))
            for doc in anchors:
                if doc in scores:
                    scores[doc] += 12
            self.reranked += len(hits)
            hits.sort(key=scores.get,reverse=True)
            seeds = hits[:2]
            # Follow shared low-fanout terms from model-selected evidence.
            prior = {}
            links = set()
            for s in seeds:
                links.update(pairs(s[:320])-phrases)
                for w in sorted(words(s)-original):
                    freq = len(self.store.candidates(w))
                    if 0<freq<=64:
                        prior[w] = (1+int(w.decode() in s[:220].lower()))/(freq**.35)
            bridges = list(dict.fromkeys(d for seed in seeds for d in self.follow(seed[:320])))
            expanded = self.search(sorted(prior,key=prior.get,reverse=True)[:36],80,links)
            more = [s for s in dict.fromkeys(bridges+expanded) if s not in scores][:12]
            if more:
                for doc,value in zip(more,ranker(q,more)):
                    scores[doc] = value+min(6,3*len(pairs(doc[:140]) & links))
                self.reranked += len(more)
                for doc in bridges:
                    if doc in scores and doc not in seeds:
                        scores[doc] += 8
                hits = sorted(scores,key=scores.get,reverse=True)
        original = {w for w in original if len(self.store.candidates(w))}
        result = []
        covered = set()
        for step in range((4 if self.titles else 2) if self.learn else 5):
            if not hits:
                break
            s = max(hits,key=lambda x:(scores[x] if ranker else -hits.index(x))+
                    1.5*len((words(x)&original)-covered)+(1 if self.learn else 3)*len(pairs(x[:120]) & phrases))
            hits.remove(s)
            covered.update(words(s))
            result.extend(model.ids(s+'\n\n')[:min(budget-len(result),256)])
            if budget-len(result)<48:
                break
        return result

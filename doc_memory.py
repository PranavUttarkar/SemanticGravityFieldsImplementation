"""Compact paragraph postings and a full-text control with the same passage budget."""
from array import array
import math
import re
import sqlite3
import tempfile
import zlib
import numpy as np
from packed import Packed,WORD
from unified import paragraphs


def documents(body):
    for para in paragraphs(body):
        if para.strip():
            # The shared evaluation collection uses an optional record label.
            yield para.removeprefix('Entry\n')


def render(model,hits):
    result = []
    for text in hits[:3]:
        result += model.ids(text+'\n\n')[:180]
    return result


class BM25:
    layout = 'prose'
    small = ''
    bytes = reads = reranked = 0

    def __init__(self,body):
        self.db = sqlite3.connect('')
        self.db.execute('PRAGMA cache_size=-1024')
        self.db.execute('CREATE VIRTUAL TABLE docs USING fts5(text)')
        self.db.executemany('INSERT INTO docs VALUES(?)',((s,) for s in documents(body)))
        self.db.commit()
        self.db.execute('PRAGMA query_only=on')
        self.disk = self.db.execute('PRAGMA page_count').fetchone()[0]*self.db.execute('PRAGMA page_size').fetchone()[0]

    def rank(self,q):
        terms = list(dict.fromkeys(re.findall(r'\w{2,}',q.lower())))[:64]
        query = ' OR '.join('"'+t+'"' for t in terms)
        if not query:
            return []
        hits = [text for text, in self.db.execute(
            'SELECT text FROM docs WHERE docs MATCH ? ORDER BY rank LIMIT 3',(query,))]
        return hits

    def retrieve(self,model,q):
        return render(model,self.rank(q))

    def close(self):
        self.db.close()


def title_key(text):
    return b'@'+(' '.join(re.findall(r'\w+',text.casefold()))).encode()


def titles(text):
    ws = re.findall(r'\w+',text)
    for i,w in enumerate(ws):
        if w[0].isupper():
            for j in range(1,min(7,len(ws)-i+1)):
                if j>1 or len(w)>=5:
                    yield title_key(' '.join(ws[i:i+j]))


class ParagraphMemory(Packed):
    """Postings identify passages individually. The payload is compressed in groups."""
    group = 12
    layout = 'prose'
    small = ''
    bytes = reranked = 0
    def __init__(self,body):
        self.file = tempfile.TemporaryFile()
        offsets = array('Q',[0])
        postings = array('Q')
        parts = []
        lengths = array('H')
        def flush():
            self.file.write(zlib.compress(b'\0'.join(parts),1))
            parts.clear()
            offsets.append(self.file.tell())
        records = documents(body) if isinstance(body,str) else body
        for i,text in enumerate(records):
            if i>=65536 or '\0' in text:
                raise ValueError('Expected up to 65536 NUL-free records')
            raw = text.encode()
            parts.append(raw)
            keys = {m[0].lower() for m in WORD.finditer(raw)}
            lengths.append(min(len(keys),65535))
            keys.add(title_key(text.partition('\n')[0]))
            postings.extend(((zlib.crc32(key)&0xffffff)<<16)|i for key in keys)
            if len(parts)==self.group:
                flush()
        if parts:
            flush()
        self.n = len(lengths)
        self.lengths = np.frombuffer(lengths,dtype=np.uint16)
        self._directory(offsets,postings)
        self.disk += self.lengths.nbytes

    def rank(self,q,edges):
        base = np.zeros(self.n,dtype='f')
        tokens = {m[0].lower() for m in WORD.finditer(q.encode())}
        postings = []
        for w in sorted(tokens):
            ids = self.candidates(w)
            if len(ids):
                weight = math.log1p(self.n/len(ids))
                base[ids] += weight
                postings.append((w,weight,ids))
        base /= .65+.35*self.lengths/self.lengths.mean()
        def mentions(text):
            result = {}
            for key in sorted(set(titles(text))):
                ids = self.candidates(key)
                if 0<len(ids)<=8:
                    for i in ids:
                        result[int(i)] = max(result.get(int(i),0),len(key.split())/len(ids)**.5)
            return result
        direct = mentions(q)
        for i,weight in direct.items():
            base[i] += 5*min(3,weight)
        pages = {}
        def fetch(i):
            p,slot = divmod(int(i),self.group)
            if p not in pages:
                pages[p] = self.page(p).split(b'\0')
            return pages[p][slot].decode()
        # Resolve collisions on the shortlist. Reward contiguous query phrases.
        def bigrams(s):
            ws = re.findall(r'\w+',s.lower())
            return {(a,b) for a,b in zip(ws,ws[1:]) if len(a)+len(b)>=7}
        phrases = bigrams(q)
        shortlist = np.argsort(-base,kind='stable')[:32]
        values = {}
        for i in shortlist:
            if base[i]<=0:
                break
            s = fetch(i)
            actual = {m[0].lower() for m in WORD.finditer(s.encode())}
            if not actual&tokens and i not in direct:
                continue
            values[int(i)] = base[i]+3*len(phrases&bigrams(s))
        if edges and values:
            best = max(values,key=values.get)
            seed = fetch(best)
            for i,weight in mentions(seed[:390]).items():
                if i==best or i in direct:
                    continue
                values[i] = min(values[best]-.1,values.get(i,base[i])+5*min(weight,3))
        self.reads = len(pages)
        result = [fetch(i) for i in sorted(values,key=values.get,reverse=True)[:3]]
        self.reads = len(pages)
        return result

    def retrieve(self,model,q,edges=True):
        return render(model,self.rank(q,edges))

"""Compressed text pages with a lossy posting directory and verified reads."""
import math
import re
import tempfile
import zlib
from collections import defaultdict
from array import array

import numpy as np

WORD = re.compile(rb'[a-zA-Z0-9_]{3,}(?:-[a-zA-Z0-9_]+)*')


def bucket(term):
    return zlib.crc32(term.lower()) & 65535


class Packed:
    """Drop high-fanout postings. Verify collisions against the decoded source."""
    def __init__(self,body):
        self.file = tempfile.TemporaryFile()
        offsets = array('Q',[0])
        postings = array('I')
        raw = body.encode()
        start = 0
        while start<len(raw):
            end = min(start+8192,len(raw))
            if end<len(raw):
                end = raw.rfind(b'\n',start+4096,end)+1 or end
            page = raw[start:end]
            page_id = len(offsets)-1
            if page_id>=65536:
                raise ValueError('Shard documents over 65536 pages')
            postings.extend((key<<16)|page_id for key in {bucket(m[0]) for m in WORD.finditer(page)})
            self.file.write(zlib.compress(page,1))
            offsets.append(self.file.tell())
            start = end
        self.n = len(offsets)-1
        entries = np.frombuffer(postings,dtype=np.uint32)
        entries.sort()
        counts = np.bincount(entries>>16,minlength=65536)
        cap = max(8,self.n//10)
        live = counts<=cap
        self.offset = self.file.tell()
        self.file.write(offsets)
        self.directory = self.file.tell()
        self.file.write(np.r_[0,np.cumsum(counts*live)].astype(np.uint32))
        self.data = self.file.tell()
        self.file.write(entries[live[entries>>16]].astype(np.uint16))
        self.disk = self.file.tell()
        self.file.flush()

    def page(self,p):
        self.file.seek(self.offset+8*p)
        a,b = map(int,np.frombuffer(self.file.read(16),dtype=np.uint64))
        self.file.seek(a)
        return zlib.decompress(self.file.read(b-a))

    def candidates(self,term):
        self.file.seek(self.directory+4*bucket(term))
        a,b = map(int,np.frombuffer(self.file.read(8),dtype=np.uint32))
        self.file.seek(self.data+2*a)
        return np.frombuffer(self.file.read(2*(b-a)),dtype=np.uint16)

    def retrieve(self,model,q,depth=1,budget=384):
        original = {m[0].lower() for m in WORD.finditer(q.encode())}
        seen = set()
        frontier = sorted(original)
        evidence = {}
        self.reads = 0
        for step in range(depth):
            choices = defaultdict(list)
            for term in frontier:
                if term in seen:
                    continue
                seen.add(term)
                ids = self.candidates(term)
                for p in ids:
                    choices[int(p)].append((term,1/(len(ids)+1)))
            pages = sorted(choices,key=lambda p:-sum(v for _,v in choices[p]))[:24]
            next_words = {}
            for p in pages:
                page = self.page(p)
                self.reads += 1
                for i,line in enumerate(page.splitlines()):
                    words = {m[0].lower() for m in WORD.finditer(line)}
                    score = sum(v for term,v in choices[p] if term in words)
                    if not score:
                        continue
                    ranking = score/(step+1)
                    if len(line)>960:
                        key = max(((v,t) for t,v in choices[p] if t in words))[1]
                        pos = line.lower().find(key)
                        line = line[max(0,pos-220):pos+320]
                    if (p,i) not in evidence:
                        evidence[p,i] = (ranking,line)
                    if step+1<depth:
                        for w in sorted(words-seen):
                            if len(w)>=5:
                                next_words[w] = max(next_words.get(w,0),ranking)
            frontier = sorted(next_words,key=next_words.get,reverse=True)[:16]
        if not evidence:
            return model.ids(self.page(self.n-1).decode(errors='replace')[-1024:])[-budget:]
        top = sorted(evidence,key=lambda x:(-evidence[x][0],x))[:8]
        result = []
        for p in top:
            result += model.ids(evidence[p][1].decode(errors='replace')+'\n')
            if len(result)>=budget:
                break
        return result[:budget]

    def close(self):
        self.file.close()

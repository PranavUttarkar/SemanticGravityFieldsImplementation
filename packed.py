"""Compressed text pages with a lossy posting directory and verified reads."""
import sqlite3
import re
import tempfile
import zlib
from collections import defaultdict
from array import array

import numpy as np

WORD = re.compile(rb'[a-zA-Z0-9_]{3,}(?:-[a-zA-Z0-9_]+)*')


def page_blocks(body):
    """Bound UTF-8 staging without changing the original page boundaries."""
    chunks = (body[i:i+32768] for i in range(0,len(body),32768)) if isinstance(body,str) else body
    buf = bytearray()
    for chunk in chunks:
        buf.extend(chunk.encode())
        while len(buf)>8192:
            end = buf.rfind(b'\n',4096,8192)+1 or 8192
            yield bytes(buf[:end])
            del buf[:end]
    if buf:
        yield bytes(buf)


class Packed:
    """Drop high-fanout postings. Verify collisions against the decoded source."""
    def __init__(self,body,retain_common=False,precise=False):
        self.file = tempfile.TemporaryFile()
        offsets = array('Q',[0])
        postings = array('Q')
        for page in page_blocks(body):
            page_id = len(offsets)-1
            if page_id>=65536:
                raise ValueError('Shard documents over 65536 pages')
            postings.extend((key<<16)|page_id for key in {zlib.crc32(m[0].lower()) & 0xffffff for m in WORD.finditer(page)})
            self.file.write(zlib.compress(page,1))
            offsets.append(self.file.tell())
        self.n = len(offsets)-1
        self._directory(offsets,postings,retain_common,precise)

    def _directory(self,offsets,postings,retain_common=False,precise=False):
        entries = np.frombuffer(postings,dtype=np.uint64)
        entries.sort()
        if precise and len(entries) and not retain_common:
            # Apply the fanout limit to a complete 24-bit tag before grouping
            # by the 16-bit directory address. Adjacent tags share no quota.
            keys = (entries>>16).astype(np.uint32)
            sizes = np.diff(np.r_[0,np.flatnonzero(keys[1:]!=keys[:-1])+1,len(keys)])
            entries = entries[np.repeat(sizes<=max(8,self.n//10),sizes)]
            retain_common = True
        buckets = (entries>>24).astype(np.int32)
        counts = np.bincount(buckets,minlength=65536)
        cap = max(8,self.n//10)
        live = np.ones_like(counts,dtype=bool) if retain_common else counts<=cap
        self.offset = self.file.tell()
        self.file.write(offsets)
        self.directory = self.file.tell()
        self.file.write(np.r_[0,np.cumsum(counts*live)].astype(np.uint32))
        self.data = self.file.tell()
        kept = entries[live[buckets]]
        self.file.write(kept.astype(np.uint16))
        self.tags = self.file.tell()
        self.file.write((kept>>16).astype(np.uint8))
        self.disk = self.file.tell()
        self.file.flush()

    def page(self,p):
        self.file.seek(self.offset+8*p)
        a,b = map(int,np.frombuffer(self.file.read(16),dtype=np.uint64))
        self.file.seek(a)
        return zlib.decompress(self.file.read(b-a))

    def candidates(self,term):
        self.file.seek(self.directory+4*((zlib.crc32(term.lower())>>8) & 65535))
        a,b = map(int,np.frombuffer(self.file.read(8),dtype=np.uint32))
        self.file.seek(self.data+2*a)
        ids = np.frombuffer(self.file.read(2*(b-a)),dtype=np.uint16)
        self.file.seek(self.tags+a)
        tags = np.frombuffer(self.file.read(b-a),dtype=np.uint8)
        return ids[tags==zlib.crc32(term.lower())%256]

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
                # Most postings point to one or two lines in a page. First find
                # candidate lines in C, then verify the original word boundaries.
                lower = page.lower()
                offsets = set()
                for term,_ in choices[p]:
                    at = lower.find(term)
                    while at>=0:
                        offsets.add(lower.rfind(b'\n',0,at)+1)
                        at = lower.find(term,at+len(term))
                for i in sorted(offsets):
                    end = page.find(b'\n',i)
                    line = page[i:end if end>=0 else len(page)]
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


class ExactPages(Packed):
    """Same page boundaries, expansion, reader and budget with SQLite FTS5 postings."""
    def __init__(self,body):
        self.db = sqlite3.connect('')
        self.db.execute('CREATE VIRTUAL TABLE doc USING fts5(body,detail=none,columnsize=0)')
        raw = body.encode()
        self.n = start = 0
        while start<len(raw):
            end = min(start+8192,len(raw))
            if end<len(raw):
                end = raw.rfind(b'\n',start+4096,end)+1 or end
            page = raw[start:end].decode(errors='replace')
            self.db.execute('INSERT INTO doc(rowid,body) VALUES(?,?)',(self.n,page))
            self.n += 1
            start = end
        self.db.commit()
        self.db.execute('PRAGMA query_only=on')
        self.disk = self.db.execute('PRAGMA page_count').fetchone()[0]*self.db.execute('PRAGMA page_size').fetchone()[0]

    def candidates(self,term):
        cap = max(8,self.n//10)
        ids = [i for i, in self.db.execute('SELECT rowid FROM doc WHERE doc MATCH ? LIMIT ?',
               ('"'+term.decode()+'"',cap+1))]
        return ids if len(ids)<=cap else []

    def page(self,p):
        return self.db.execute('SELECT body FROM doc WHERE rowid=?',(p,)).fetchone()[0].encode()

    def close(self):
        self.db.close()

"""Read-only fan-out from a text index and optional distilled KV."""
import copy
import heapq
import io
import random
import re
import sqlite3

import torch

from field import Config, rotate
from reuse import feed, size
from sparse import bounds
from stream_select import blocks


def branch(cache):
    # Full, local and sink-only Field.read rebind their state on append.
    return [copy.copy(x) for x in cache]


def extra_bytes(items):
    return sum(t.untyped_storage().nbytes() for t in items)


def retained(cache):
    return size(cache)+sum(extra_bytes(getattr(f,'pages',()))+
                           extra_bytes(getattr(f,'memory',())) for f in cache)


def page_cache(model, cache):
    for f in cache[4::5]:
        pos = torch.arange(len(f.exact),device=f.exact.device)
        f.pages = bounds(rotate(f.exact[:,0],pos,model.freq[512]),16)


def chunks(body):
    # Break long lines on whitespace, coalesce short adjacent records.
    pending = ''
    for block in blocks(io.StringIO(body)):
        for line in block.splitlines(keepends=True):
            while len(line)>520:
                end = line.rfind(' ',320,520)+1 or 480
                yield pending+line[:end]
                pending,line = '',line[end:]
            if len(pending)+len(line)>440:
                yield pending
                pending = ''
            pending += line
    if pending:
        yield pending


class Index:
    def __init__(self,body,paragraphs=False):
        self.db = db = sqlite3.connect('')
        db.execute('PRAGMA cache_size=-1024')
        db.execute('CREATE VIRTUAL TABLE doc USING fts5(body,detail=full)')
        db.execute('CREATE VIRTUAL TABLE vocab USING fts5vocab(doc,row)')
        rng = random.Random(1235)
        sample = []
        self.n = 0
        source = (s for s in body.split('\n\n') if s.strip()) if paragraphs else chunks(body)
        for i,s in enumerate(source,1):
            db.execute('INSERT INTO doc VALUES(?)',(s,))
            # Weighted reservoir, favor pages with diverse vocabulary.
            words = re.findall(r'\w+',s.lower())
            weight = .1+len(set(words))/max(1,len(words))
            heapq.heappush(sample,(rng.random()**(1/weight),i,s))
            if len(sample)>8:
                heapq.heappop(sample)
            self.n = i
        db.commit()
        db.execute('PRAGMA query_only=on')
        self.preview = ''.join(s for _,i,s in sorted(sample,key=lambda a:a[1]))
        self.disk = db.execute('PRAGMA page_count').fetchone()[0]*db.execute('PRAGMA page_size').fetchone()[0]
        self.first = body[:280]

    def retrieve(self,model,question,budget=768):
        words = list(dict.fromkeys(re.findall(r'\w{2,}',question.lower())))[:48]
        terms = []
        for w in words:
            freq = self.db.execute('SELECT doc FROM vocab WHERE term=?',(w,)).fetchone()
            if freq and freq[0]<=max(8,self.n*.15):
                terms.append('"'+w+'"')
        phrases = re.findall(r'\w+(?:-\w+)+',question.lower())
        terms.extend('"'+p+'"' for p in phrases[:12])
        if self.n<=6:
            ranked = list(self.db.execute('SELECT rowid,body FROM doc ORDER BY rowid'))
        elif terms:
            ranked = list(self.db.execute('SELECT rowid,body FROM doc WHERE doc MATCH ? ORDER BY rank LIMIT 48',
                                         (' OR '.join(terms),)))
        else:
            ranked = []
        if not ranked:
            ranked = list(self.db.execute('SELECT rowid,body FROM doc ORDER BY rowid DESC LIMIT 10'))
        if getattr(self,'rerank',False):
            ranked = rerank(ranked,terms)
        header = [] if any(i==1 for i,_ in ranked[:1]) else model.ids(self.first)[:44]
        room = budget-len(header)
        selected = []
        for pos,text in ranked:
            tokens = model.ids('\n'+text)[:room]
            selected.append((pos,tokens))
            room -= len(tokens)
            if room<32:
                break
        return header+[t for _,part in sorted(selected) for t in part]

    def close(self):
        self.db.close()


def distill(model,head,index):
    # Only sampled passages enter the field. Raw passages remain retrievable.
    ids = model.ids(index.preview)[:1024]
    cache = model.cache(Config(anchor=len(head),window=128,wells=128,protection=0.,sharpen=True))
    feed(model,cache,head+ids)
    memories = []
    for f in cache[4::5]:
        # Include residual content before discarding unmerged exact KV.
        rest = f.exact[len(head):]
        keep = f.keep[len(head):]
        pos = torch.arange(f.length-len(rest),f.length,device=rest.device)
        f.absorb(rest[keep],pos[keep])
        if len(f.mass):
            k = rotate(f.gist[:,0],(f.pos-f.length).clamp_min(-512),model.freq[512])
            memories.append((k,f.gist[:,1].clone(),f.mass))
        else:
            memories.append(())
    return memories,len(ids)+len(head)


def attach(cache,memories):
    for f,bank in zip(cache[4::5],memories):
        if bank:
            f.memory = bank


def rerank(pages,terms):
    seen = set()
    filtered = []
    for rank,(pos,text) in enumerate(pages):
        key = ' '.join(text.splitlines()[-1].lower().split())[:160]
        if key in seen:
            continue
        seen.add(key)
        terms_lc = [t.strip('"') for t in terms]
        lead = text.lower()[:180]
        matches = sum(w in lead for w in terms_lc)
        coverage = sum(w in text.lower() for w in terms_lc)
        filtered.append((matches+coverage+4/(rank+1),pos,text))
    return [(p,t) for _,p,t in sorted(filtered,reverse=True)]

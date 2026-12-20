"""Approximate recurrence across six regions. No term counts or answer rankings."""
import re
import zlib
import numpy as np


def recurrence(text,bits=22,dual=False):
    # One byte per hash slot. Each bit marks presence in a source region.
    slots = np.zeros(1<<bits,np.uint8)
    second = np.zeros_like(slots) if dual else None
    words = re.compile(rb'[a-zA-Z]{3,}')
    raw = text.encode()
    width = (len(raw)+5)//6
    def batches():
        for j in range(6):
            start = j*width
            stop = min(len(raw),start+width)
            yield j, start, stop
    for j,start,stop in batches():
        idx = np.fromiter((zlib.crc32(m[0].lower()) for m in words.finditer(raw,start,stop)),np.uint32)
        slots[idx & (len(slots)-1)] |= 1<<j
        if dual:
            alt = np.fromiter((zlib.crc32(m[0].lower()[::-1]) for m in words.finditer(raw,start,stop)),np.uint32)
            second[alt & (len(slots)-1)] |= 1<<j
    # Sample occurrences uniformly across the stream, no sorting by frequency.
    rng = np.random.default_rng(317)
    samples = []
    for j,start,stop in batches():
        hits = [m for m in words.finditer(raw,start,stop)
                if slots[zlib.crc32(m[0].lower()) & (len(slots)-1)]==63 and
                (not dual or second[zlib.crc32(m[0].lower()[::-1]) & (len(slots)-1)]==63)]
        for k in sorted(rng.choice(len(hits),min(64,len(hits)),replace=False)):
            m = hits[k]
            samples.append((m[0].decode(),raw[max(0,m.start()-14):m.end()+14].decode(errors='replace')))
    return samples


def prepare_stream(index,body):
    # Extra posting sample for unbroken streams of text. No question available.
    index.samples = recurrence(body) if re.search(r'(?m)^[^\n]{65536}',body) else []
    index.samples_bytes = sum(len(a.encode())+len(b.encode()) for a,b in index.samples)


def recall(index,model,q,mode):
    if index.samples:
        if mode=='spans':
            # Raw neighborhoods retain competing evidence around each match.
            text = '\n'.join(b for a,b in index.samples)
        else:
            text = ' '.join(a for a,b in index.samples)
        return model.ids(index.first.split('\n')[0][:135]+'\n')+model.ids(text)[:1088]
    return index.retrieve(model,q,1024)

"""Two-pass disk reader for focus. Input is a seekable text file with LF newlines."""
from collections import Counter
import heapq
import math
import re


def blocks(src, block=65536):
    src.seek(0)
    seen = {}
    continuation = False
    pending = []
    size = 0
    while True:
        line = src.readline(block)
        if not line:
            break
        if not continuation and line=='\n':
            continue
        if not continuation and len(line)<=512:
            if line in seen:
                continue
            if len(seen)==512:
                del seen[next(iter(seen))]
            seen[line] = None
        continuation = not line.endswith('\n')
        pending.append(line)
        size += len(line)
        if size>=block:
            yield ''.join(pending)
            pending = []
            size = 0
    if pending:
        yield ''.join(pending)


def windows(src, callback=None):
    buf = ''
    offset = 0
    pos = 160
    for chunk in blocks(src):
        if callback:
            callback(chunk)
        buf += chunk
        while pos+400 <= offset+len(buf):
            yield pos,buf[pos-offset-80:pos-offset+400]
            pos += 400
        buf = buf[pos-offset-80:]
        offset = pos-80
    if pos < offset+len(buf):
        yield pos,buf[pos-offset-80:]


def stream_select(src, query, encode, budget=768):
    terms = sorted(set(re.findall(r'\w+',query.lower())))
    patterns = dict.fromkeys(w for w in re.findall(r'[\w-]+',query.lower()) if len(w)>=4)
    anchors = {w:[] for w in patterns}
    overlap = max(300,max(map(len,patterns),default=0))
    head = ''
    n = 0
    buf = ''
    cursor = 0
    expanded = False

    def scan(chunk, final=False):
        nonlocal n,head,cursor,buf,expanded
        if len(head)<2500:
            head += chunk[:2500-len(head)]
        base = n-len(buf)
        buf += chunk
        n += len(chunk)
        lower = buf.lower()
        expanded |= len(lower)!=len(buf)
        limit = n if final else max(cursor,n-overlap)
        for word,found in anchors.items():
            if len(found)>=9 or expanded:
                continue
            p = lower.find(word,cursor-base)
            while p>=0 and p+base<limit:
                left = buf.rfind('\n',max(0,p-160),p)+1
                left = left if left else max(0,p-100)
                right = buf.find('\n',p,p+300)
                right = right if right>=0 else p+230
                found.append((p+base,left+base,right+base,buf[left:right]))
                if len(found)==9:
                    break
                p = lower.find(word,p+1)
        cursor = limit
        buf = buf[max(0,cursor-base-160):]

    df = Counter()
    count = 0
    for _,page in windows(src,scan):
        lower = page.lower()
        df.update(w for w in terms if w in lower)
        count += 1
    scan('',True)
    if n<2500 and len(encode(head))<=budget:
        return encode(head)
    prefix = encode(head[:320])[:48]
    room = budget-len(prefix)
    candidates = {}
    for word,found in anchors.items():
        if len(found)<9 and not expanded:
            for p,left,right,page in found:
                candidates[p] = (len(word)/len(found),left,right,page)
    result = {}
    if candidates:
        for p in sorted(candidates,key=lambda k:candidates[k][0],reverse=True):
            _,left,right,page = candidates[p]
            if any(a<=p<b for a,b in result):
                continue
            part = encode('\n'+page)[:room]
            result[left,right] = part
            room -= len(part)
            if room<32:
                break
    else:
        weights = {w:math.log((count+1)/(f+.5)) for w,f in df.items()}
        def rank():
            for pos,page in windows(src):
                lower = page.lower()
                hits = {w:lower.count(w) for w in terms if w in lower}
                yield sum(weights[w]*v/(v+1.2) for w,v in hits.items()), pos, page
        for _,pos,page in heapq.nlargest(10,rank()):
            part = encode('\n'+page)[:room]
            result[pos] = part
            room -= len(part)
            if room<32:
                break
    return prefix+[i for k in sorted(result) for i in result[k]]

"""Cross-fit a sparse linear autoencoder on each document, then sample evidence."""
import re
import zlib
import numpy as np


def encode(x):
    # Six sparse input features and a signed reconstruction target.
    h = x.astype(np.uint64)
    h ^= h >> 16
    h *= np.uint64(0x9e3779b97f4a7c15)
    h ^= h >> 32
    g = (h* np.uint64(0xbf58476d1ce4e5b9)) ^ (h >> 27)
    return np.stack([(v >> j) & 524287 for v in (h,g) for j in (0,19,38)],1).astype('i'), \
        (((h[:,None] >> np.arange(54,64,dtype=np.uint64)) & 1).astype('f')*2-1)


def fit_predict(train,test):
    w = np.zeros((6,524288,10),'f')
    heads = np.arange(6)
    for start in range(0,len(train),4096):
        # One SGD update per patch. Repeated tokens within a patch share a loss.
        keys,y = encode(np.unique(train[start:start+4096]))
        error = y-w[heads,keys].sum(1)
        for j in heads:
            np.add.at(w[j],keys[:,j],.072*error)
    confidence = []
    for start in range(0,len(test),8192):
        keys,y = encode(test[start:start+8192])
        error = y-w[heads,keys].sum(1)
        confidence.append(-np.square(error).mean(1))
    return np.concatenate(confidence)


def quantized(train,test):
    """Online 8-bit fast weights. Expand only the current block for SGD."""
    w = np.zeros((6,524288,5),np.int8)
    heads = np.arange(6)
    def loss(x):
        keys,y = encode(x)
        return keys,y[:,:5]-w[heads,keys].sum(1,dtype=np.float32)/256
    for start in range(0,len(train),4096):
        keys,error = loss(np.unique(train[start:start+4096]))
        delta = np.rint(.072*256*error)
        for j in heads:
            # Reduce write collisions before saturation and narrowing.
            indices,inverse = np.unique(keys[:,j],return_inverse=True)
            updated = w[j,indices].astype(np.float32)
            np.add.at(updated,inverse,delta)
            w[j,indices] = np.clip(updated,-127,127)
    out = np.empty(len(test),np.float32)
    for i in range(0,len(test),8192):
        _,error = loss(test[i:i+8192])
        out[i:i+8192] = -np.square(error).mean(1)
    return out


def sample(body,limit=172,fit=fit_predict,shuffle=False):
    raw = body.encode()
    spans = re.compile(rb"[a-zA-Z0-9_]+")
    codes = np.fromiter((zlib.crc32(m[0]) for m in spans.finditer(raw)),np.uint32)
    if len(codes)<2:
        return ''
    if shuffle:
        order = np.arange(len(codes),dtype=np.int32)
        np.random.default_rng(53741).shuffle(order)
        codes = codes[order]
    a,b = np.array_split(codes,2)
    logits = np.r_[fit(b,a),fit(a,b)]
    if shuffle:
        restored = np.empty_like(logits)
        restored[order] = logits
        logits = restored
    # A stochastic softmax read without replacement, returned in source order.
    draw = 112*logits + np.random.default_rng(6173).gumbel(size=len(logits))
    k = min(limit,len(draw))
    selected = set(np.argpartition(draw,-k)[-k:].tolist())
    return ' '.join(m[0].decode() for i,m in enumerate(spans.finditer(raw)) if i in selected)

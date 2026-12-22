"""Detect saturation using prediction error, then cross-fit a slower learner."""
import numpy as np
from fast_memory import encode,fit_predict,sample


def slow(train,test):
    """Small random-feature regressor trained with low-gain SGD on a reservoir."""
    w = np.zeros((4,32768,6),dtype='f')
    heads = np.arange(4)
    def features(batch):
        x,y = encode(batch)
        return x[:,:4] & 32767,y[:,:6]
    rng = np.random.default_rng(9203)
    subset = train[rng.choice(len(train),min(32768,len(train)),replace=False)]
    for batch in np.array_split(subset,128):
        x,y = features(batch)
        error = y-w[heads,x].sum(1)
        for j in heads:
            np.add.at(w[j],x[:,j],.00020*error)
    out = np.empty(len(test),dtype='f')
    for start in range(0,len(test),4096):
        x,y = features(test[start:start+4096])
        out[start:start+len(x)] = -np.square(y-w[heads,x].sum(1)).mean(1)
    return out


def choose(train,test):
    # Switch only when a short fit already predicts a large fraction of
    # unseen positions. No query, vocabulary size or target cardinality.
    if len(train)>32768 and len(test)>4096:
        probe = slow(train,test[::max(1,len(test)//4096)])
        if np.mean(probe>-.1)>.2:
            return slow(train,test)
    return fit_predict(train,test)


def read(text):
    return sample(text,limit=172,fit=choose)

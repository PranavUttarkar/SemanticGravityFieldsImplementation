"""Query-time span union. Expand verbatim evidence in the source tokenizer's frame."""
import argparse
from bisect import bisect_left
import json
import torch

from clean import cases,digest,metric,retrieve,shortlist
from neighborhood import expand
from reuse import chat,clock,feed,size
from gemma import Gemma


def windows(n,starts,budget):
    """Distribute token capacity across anchors without duplicating overlaps."""
    if n<=budget:
        return [(0,n)]
    anchors=sorted(set([n-1]+[i for i in starts if 0<=i<n]))
    def ranges(radius):
        merged=[]
        for i in anchors:
            lo=max(0,i-radius//3)
            hi=min(n,lo+radius)
            lo=max(0,hi-radius)
            if merged and lo<=merged[-1][1]:
                merged[-1]=(merged[-1][0],max(merged[-1][1],hi))
            else:
                merged.append((lo,hi))
        return merged
    low,high=0,budget+1
    while high-low>1:
        mid=(low+high)//2
        if sum(b-a for a,b in ranges(mid))<=budget:
            low=mid
        else:
            high=mid
    return ranges(low)


def choose(model,body,q,budget):
    enc=model.tok.encode(body,add_special_tokens=False)
    n=len(enc.ids)
    db=retrieve(model,body,enc.offsets,n)
    try:
        records=expand(db,q,model,128)
        starts=[]
        for text,context in records:
            row=db.execute('SELECT pos FROM corpus WHERE text=? AND context=? ORDER BY pos DESC LIMIT 1',
                           (text,context)).fetchone()
            starts.append(int(row[0]))
    finally:
        db.close()
    pieces=windows(n,starts,budget)
    return [tok for a,b in pieces for tok in enc.ids[a:b]],pieces


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('budget',type=int,choices=[768,1536])
    p.add_argument('output')
    a=p.parse_args()
    torch.set_num_threads(4)
    model=Gemma(device='cuda' if torch.cuda.is_available() else 'cpu')
    head=chat(model)
    with open(a.output,'x',encoding='utf8') as out:
        for l,t,i,x,y in cases('8192',model.tok):
            body,_,q=x.rpartition('\n')
            start=clock()
            ids,pieces=choose(model,body+'\n',q,a.budget)
            cache=model.cache(full=True)
            feed(model,cache,head+ids)
            n=size(cache)
            answer=model.generate(cache,model.ids(q+'<turn|>\n<|turn>model\n'),128)
            r=dict(mode='windows'+str(a.budget),task=t,index=i,length=l,input_sha256=digest(x),
                   score=metric(t,answer,y),answer=answer,intervals=pieces,bytes=n,
                   seconds=round(clock()-start,3))
            print(json.dumps(r),file=out,flush=True)
            print(a.budget,t,i,r['score'],flush=True)

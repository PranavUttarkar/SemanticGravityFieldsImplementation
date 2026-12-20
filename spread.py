"""Query-local temporal diversification of close lexical ties. No generated summaries."""
import json
import re
import time
from collections import defaultdict
import torch
from clean import novel,digest,metric,shortlist
from gemma import Gemma
from reuse import Document,chat,clock


def spread(db,question,model,budget):
    terms=list(dict.fromkeys(re.findall(r'\w{2,}',question.lower())))[:64]
    if not terms:
        return []
    query=' OR '.join('"'+w+'"' for w in terms)
    # A second pass avoids retaining every candidate in Python. A small
    # number of distinct positions suffices even for a ubiquitous term.
    first=db.execute('SELECT rank FROM corpus WHERE corpus MATCH ? ORDER BY rank LIMIT 1',(query,)).fetchone()
    if first is None:
        return []
    threshold=first[0]+abs(first[0])*.10
    sql=' FROM corpus WHERE corpus MATCH ? AND rank<=?'
    args=(query,threshold)
    n,lo,hi=db.execute('SELECT count(*),min(pos),max(pos)'+sql,args).fetchone()
    if n<=4:
        return shortlist(db,question,model,budget)
    bins=min(12,n)
    bucket={}
    for text,ctx,pos,rank in db.execute('SELECT text,context,pos,rank'+sql,args):
        b=(pos-lo)*bins//(hi-lo+1)
        middle=lo+(b+.5)*(hi-lo+1)/bins
        order=(rank,abs(pos-middle),pos)
        if b not in bucket or order<bucket[b][0]:
            bucket[b]=(order,text,ctx,pos)
    # Cover the largest unexplored interval first when budget is tight.
    picked={}
    chosen=[]
    while bucket:
        b=max(sorted(bucket),key=lambda j:min([abs(j-p) for p in chosen] or [-abs(j-bins/2)]))
        _,text,ctx,pos=bucket.pop(b)
        cost=len(model.ids(text))
        if 0<cost<=budget:
            picked[pos]=(text,ctx)
            budget-=cost
            chosen.append(b)
    return [picked[p] for p in sorted(picked)] or shortlist(db,question,model,budget)


def holdout(tok):
    for i in range(12):
        # Shift both names and answers. Mix old conflicting and ordinary
        # suffixes. The policy never receives the seed, branch or labels.
        index=[0,1,2,5][i%4]
        task,x,y=novel(tok,65536,index,seed=103261+i,hard=i%4==2)
        yield i,task,x,y


if __name__=='__main__':
    import sys
    torch.set_num_threads(4)
    model=Gemma(device='cuda' if torch.cuda.is_available() else 'cpu')
    head=chat(model)
    with open(sys.argv[1],'x',encoding='utf8') as out:
        for i,t,x,y in holdout(model.tok):
            body,_,q=x.rpartition('\n')
            start=clock()
            doc=Document(model,head,body+'\n','prefix')
            setup=clock()-start
            for method,choose in [('recent',shortlist),('spread',spread)][::1 if i%2==0 else -1]:
                start=clock()
                branch,tail,ev=doc.prepare(q,choose)
                answer=model.generate(branch,tail,48)
                elapsed=clock()-start
                row=dict(task=t,index=i,input_sha256=digest(x),length=doc.length,method=method,
                         setup=setup,seconds=elapsed,evidence=ev,answer=answer,score=metric(t,answer,y))
                print(json.dumps(row),file=out,flush=True)
                print('spread-test',i,method,row['score'],flush=True)
                del branch
            doc.close()

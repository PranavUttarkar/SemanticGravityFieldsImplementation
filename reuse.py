"""Question fan-out from an immutable prefix. Each question has a fresh answer branch."""
import argparse
import copy
import json
import random
import time
from pathlib import Path
import torch
from clean import cases,digest,metric,retrieve,shortlist
from field import Config
from gemma import Gemma
from reference import archive,ROOT


def clock():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def chat(model):
    with archive() as z:
        message=json.loads(z.read(ROOT+'system_prompts.json'))['ruler_and_deep4y']['text']
    return model.ids('<bos><|turn>system\n'+message+'<turn|>\n')+model.ids('<|turn>user\n')


def preview(ids):
    # Eight equal-area slices provide coverage without parsing semantics.
    # The tail remains unmodified. No query or label enters this function.
    if len(ids)<=512:
        return ids
    old=len(ids)-320
    return [tok for i in range(8) for tok in ids[(2*i+1)*old//16-12:(2*i+1)*old//16+12]]+ids[-320:]


def feed(model,cache,ids):
    for i in range(0,len(ids),128):
        model.feed(cache,ids[i:i+128],False)


def matched_recent(length,anchor):
    """Retain the same tail as 128-token ingestion with batched overflow."""
    seen=0
    for start in range(0,length,128):
        seen+=min(128,length-start)
        if seen>=anchor+384+128:
            seen=anchor+384
    return seen-anchor


class Document:
    def __init__(self,model,head,body,method):
        self.model=model
        self.method=method
        self.db=None
        self.head=head
        enc=model.tok.encode(body,add_special_tokens=False)
        self.length=len(enc.ids)
        self.base=model.cache(Config(),full=method!='field')
        if method=='full':
            feed(model,self.base,head+enc.ids)
            return
        if method=='field':
            feed(model,self.base,head+enc.ids)
            self.recent=len(self.base[4].exact)-47
        else:
            self.recent=min(320,self.length)
            if method=='prefix':
                feed(model,self.base,head+preview(enc.ids))
            elif method=='tail':
                feed(model,self.base,head+enc.ids[-self.recent:])
            elif method in ('rag','compact'):
                if method=='compact':
                    self.recent=min(self.length,matched_recent(len(head)+self.length,len(head)-3))
                self.tail=enc.ids[-self.recent:]
            else:
                raise ValueError(method)
        self.db=retrieve(model,body,enc.offsets,self.length-self.recent)

    def prepare(self,question,choose=shortlist):
        # Field.read rebinds exact/keep tensors. A field's mutable centroid
        # tensors require private copies for a new independent question.
        branch=[copy.copy(f) for f in self.base]
        if self.method=='field':
            for f in branch:
                for name in ('mass','pos','usage','gist'):
                    setattr(f,name,getattr(f,name).clone())
        records=[]
        if self.db is not None:
            records=choose(self.db,question,self.model,128)
            ids=[i for t,_ in records for i in self.model.ids(t)]
            if self.method=='field':
                from orbital import joint
                joint(self.model,branch,self.head[:-len(self.model.ids('<|turn>user\n'))],records)
            elif self.method in ('rag','compact'):
                feed(self.model,branch,self.head+ids+self.tail)
            else:
                feed(self.model,branch,ids)
        return branch,self.model.ids(question+'<turn|>\n<|turn>model\n'),digest(json.dumps(records))

    def close(self):
        if self.db is not None:
            self.db.close()


def workload(tok,length):
    rng=random.Random(720613+length)
    labels=[a+' '+b for a in 'Azure Bronze Lime Amber Ivory Cobalt Silver Copper'.split()
            for b in 'Meadow Peak Reed Garden Village Harbor'.split()]
    rng.shuffle(labels)
    values=iter(rng.sample(range(1000000,10000000),5000))
    lines=[f'{rng.choice(labels[6:])} checked crate {next(values)} before dispatch.\n' for _ in range(length//12)]
    n=int(len(lines)*length/len(tok.encode(''.join(lines),add_special_tokens=False).ids))
    lines=lines[:n]
    questions=[]
    for i,key in enumerate(labels[:6]):
        refs=[]
        for j in range(1+i%3):
            v=str(next(values))
            lines[int((1+i+6*j)*n/21)]=f'{key} checked crate {v} before dispatch.\n'
            refs.append(v)
        questions.append((f'Which crate numbers did {key} check? List all of them, numbers only.',refs))
    return ''.join(lines),questions


def size(cache):
    return sum(f.nbytes() for f in cache)


def benchmark(model,head,out):
    # Warm up CUDA kernels before timing. Model loading and test generation excluded.
    warm=model.cache(full=True)
    feed(model,warm,head*4)
    model.generate(warm,head,2)
    del warm
    for length in (8192,32768):
        body,questions=workload(model.tok,length)
        for method in ('full','field','prefix','rag','tail'):
            start=clock()
            doc=Document(model,head,body,method)
            setup=clock()-start
            disk=0 if doc.db is None else doc.db.execute('PRAGMA page_count').fetchone()[0]*doc.db.execute('PRAGMA page_size').fetchone()[0]
            for i,(question,refs) in enumerate(questions):
                start=clock()
                cache,tail,evidence=doc.prepare(question)
                before=size(cache)
                ready=clock()
                token=int(model.feed(cache,tail).argmax())
                first=clock()
                ids=[]
                for j in range(48):
                    if token in (1,106):
                        break
                    ids.append(token)
                    if j<47:
                        token=int(model.feed(cache,[token]).argmax())
                end=clock()
                answer=model.tok.decode(ids)
                row=dict(length=length,actual=doc.length,method=method,index=i,setup=setup,
                         prepare=ready-start,ttft=first-start,total=end-start,tokens=len(ids),
                         resident=size(doc.base),active=before,db=disk,
                         input_sha256=digest(body+question),evidence=evidence,answer=answer,
                         score=metric('lookup',answer,refs))
                print(json.dumps(row),file=out,flush=True)
                print(method,length,i,row['score'],round(row['total'],3),flush=True)
                del cache
            doc.close()
            del doc


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['bench','prefix','tail','diverse'])
    parser.add_argument('output')
    args=parser.parse_args()
    torch.set_num_threads(4)
    model=Gemma(device='cuda' if torch.cuda.is_available() else 'cpu')
    head=chat(model)
    with Path(args.output).open('x',encoding='utf8') as out:
        if args.mode=='bench':
            benchmark(model,head,out)
        else:
            for l,t,i,x,refs in cases('8192',model.tok):
                body,_,q=x.rpartition('\n')
                start=clock()
                doc=Document(model,head,body+'\n','prefix' if args.mode=='prefix' else 'tail')
                if args.mode=='diverse':
                    from spread import spread
                    branch,tail,evidence=doc.prepare(q,spread)
                else:
                    branch,tail,evidence=doc.prepare(q)
                n=size(branch)
                answer=model.generate(branch,tail,128)
                doc.close()
                row=dict(mode=args.mode,task=t,index=i,length=l,input_sha256=digest(x),
                         evidence=evidence,answer=answer,bytes=n,score=metric(t,answer,refs),
                         seconds=round(clock()-start,3))
                print(json.dumps(row),file=out,flush=True)
                print(t,i,row['score'],flush=True)

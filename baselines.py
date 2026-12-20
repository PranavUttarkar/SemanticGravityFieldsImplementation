"""Matched model controls. Full native KV and query-time text retrieval."""
import argparse
import json
import time
import torch
from clean import cases,digest,metric,retrieve,shortlist
from gemma import Gemma
from reference import archive,ROOT


def baseline(model,prompt,system,mode):
    body,_,question=prompt.rpartition('\n')
    enc=model.tok.encode(body+'\n',add_special_tokens=False)
    head=system+model.ids('<|turn>user\n')
    tail=model.ids(question+'<turn|>\n<|turn>model\n')
    prefix=head+enc.ids
    info=dict(prompt_tokens=len(prefix)+len(tail))
    if mode=='rag':
        # Use the same chunk-dependent cutoff as clean.py. Gather raw text
        # from disk at question time and discard the rest before inference.
        seen=0
        for start in range(0,len(prefix),128):
            seen+=min(128,len(prefix)-start)
            if seen>=47+384+128:
                seen=47+384
        recent=seen-47
        db=retrieve(model,body+'\n',enc.offsets,len(enc.ids)-recent)
        try:
            records=shortlist(db,question,model,128)
        finally:
            db.close()
        replay=[i for text,_ in records for i in model.ids(text)]
        prefix=head+replay+enc.ids[-recent:]
        info.update(evidence=digest(json.dumps(records)),replay=len(replay),recent=recent)
    cache=model.cache(full=True)
    for start in range(0,len(prefix),128):
        model.feed(cache,prefix[start:start+128],False)
    info.update(bytes=sum(f.nbytes() for f in cache),fed=len(prefix)+len(tail))
    info['answer']=model.generate(cache,tail,128)
    return info


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('suite')
    p.add_argument('mode',choices=['full','rag'])
    p.add_argument('output')
    args=p.parse_args()
    torch.set_num_threads(4)
    model=Gemma(device='cuda' if torch.cuda.is_available() else 'cpu')
    with archive() as z:
        instruction=json.loads(z.read(ROOT+'system_prompts.json'))['ruler_and_deep4y']['text']
    system=model.ids('<bos><|turn>system\n'+instruction+'<turn|>\n')
    with open(args.output,'x',encoding='utf8') as out:
        for length,t,i,x,y in cases(args.suite,model.tok):
            start=time.monotonic()
            row=baseline(model,x,system,args.mode)
            row.update(length=length,task=t,index=i,input_sha256=digest(x),mode=args.mode,
                       score=metric(t,row['answer'],y),seconds=round(time.monotonic()-start,2))
            print(json.dumps(row),file=out,flush=True)
            print(args.mode,t,i,row['score'],row['seconds'],flush=True)

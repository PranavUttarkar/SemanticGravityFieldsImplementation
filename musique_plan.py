"""Learn query decompositions from train data and execute with bounded evidence reads.

At evaluation, the planner receives only the final question. Intermediate
answers come from the fixed span reader. No gold subquestions or answers
are available to the search implementation.
"""
import json,hashlib,random,re,time
from pathlib import Path
from contextlib import closing
import numpy as np
import torch
from setup_data import download,REV
from musique_trial import prepare
from learned_pages import LearnedPages
from span_trial import Span,word_f1
from page_trial import normalize
from transformers import AutoTokenizer,AutoModelForSeq2SeqLM

REVISION='0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab'
TRAIN_SHA='83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a'


def dataset():
    file=Path('runs/musique_train.jsonl')
    download('https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/c8f4f8c9465fb69d31a8eae894c3fd509c4ca321/musique_ans_v1.0_train.jsonl',file)
    assert hashlib.sha256(file.read_bytes()).hexdigest()==TRAIN_SHA
    rows=[json.loads(l) for l in file.read_text(encoding='utf8').splitlines()]
    pairs=[(r['question'],' || '.join(s['question'] for s in r['question_decomposition']))
           for r in rows if r['answerable'] and r['question_decomposition']]
    random.Random(541).shuffle(pairs)
    return pairs


def train():
    torch.manual_seed(541)
    name='google/flan-t5-small'
    tokenizer=AutoTokenizer.from_pretrained(name,revision=REVISION,trust_remote_code=False)
    model=AutoModelForSeq2SeqLM.from_pretrained(name,revision=REVISION,trust_remote_code=False).cuda()
    pairs=dataset()
    model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4)
    for j in range(400):
        batch=pairs[j*16:(j+1)*16]
        x=tokenizer(['Decompose this question into ordered search queries separated by ||. '+q for q,_ in batch],
                    padding=True,truncation=True,max_length=128,return_tensors='pt').to('cuda')
        labels=tokenizer(text_target=[v for _,v in batch],padding=True,truncation=True,max_length=128,return_tensors='pt').input_ids.cuda()
        labels[labels==tokenizer.pad_token_id]=-100
        loss=model(**x,labels=labels).loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if j%50==0:print('step',j,float(loss.detach()),flush=True)
    model.eval()
    model.save_pretrained('/kaggle/working/musique_planner')
    tokenizer.save_pretrained('/kaggle/working/musique_planner')
    return tokenizer,model,{q for q,_ in pairs[:6400]}


@torch.inference_mode()
def generate_plan(tokenizer,model,q):
    text='Decompose this question into ordered search queries separated by ||. '+q
    tok=tokenizer(text,return_tensors='pt').to('cuda')
    ids=model.generate(**tok,max_new_tokens=112,num_beams=2)
    out=tokenizer.decode(ids[0],skip_special_tokens=True)
    return [s.strip() for s in out.split('||') if s.strip()][:4]


def execute(store,span,q,plan,budget=6):
    if not plan:
        return [s for s,_ in store.select(q)[:budget]],0
    evidence=[]
    alternatives=[]
    predicted=[]
    calls=0
    for sub in plan:
        unresolved=False
        def replace(match):
            nonlocal unresolved
            pos=int(match.group(1))-1
            if not 0<=pos<len(predicted) or not predicted[pos]:
                unresolved=True
                return match.group(0)
            return predicted[pos]
        query=re.sub(r'#\s*(\d+)',replace,sub)
        if unresolved:
            break
        hits=store.select(query)[:2]
        if not hits:
            predicted.append('')
            continue
        # Decode only retrieved passages. Pick the learned span reader's
        # confidence-weighted extraction and retain the corresponding record.
        candidates=[]
        for text,score in hits:
            answer,p=span.answer(query,text)
            calls+=1
            candidates.append((p/(1+np.exp(-score)),answer,text))
        _,answer,text=max(candidates)
        predicted.append(answer)
        if text not in evidence:
            evidence.append(text)
        alternatives.extend(t for t,_ in hits if t!=text)
        if len(evidence)>=budget:
            break
    for text in alternatives+[t for t,_ in store.select(q)]:
        if len(evidence)>=budget:
            break
        if text not in evidence:
            evidence.append(text)
    return evidence,calls


def run():
    data=Path('.models/RULER/scripts/data/synthetic/json')
    download('https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json',data/'squad.json')
    download('https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json',data/'hotpotqa.json')
    download(f'https://huggingface.co/google/gemma-4-E2B-it/resolve/{REV}/tokenizer.json','.models/gemma/tokenizer.json')
    body,n,cases=prepare()
    from clean import digest
    assert digest(body)=='a01342761e8748695ca923b13e50f4c107c788344bd62fab009d485269eb96fd'
    tok,model,trained=train()
    span=Span()
    with closing(LearnedPages(body)) as store,open('/kaggle/working/musique_plan.jsonl','w') as f:
        for j,r in enumerate(cases[920:1120]):
            assert r['q'] not in trained
            q,gold=r['q'],set(r['gold'])
            start=time.perf_counter()
            base=[s for s,_ in store.select(q)[:6]]
            base_ms=1000*(time.perf_counter()-start)
            start=time.perf_counter()
            plan=generate_plan(tok,model,q)
            selected,calls=execute(store,span,q,plan)
            plan_ms=1000*(time.perf_counter()-start)
            row=dict(id=r['id'],actual=n,required=len(gold),steps=len(plan),span_calls=calls,
                     base_ms=base_ms,plan_ms=plan_ms,
                     base=[len(gold&set(base)),int(gold<=set(base))],
                     plan=[len(gold&set(selected)),int(gold<=set(selected))])
            for name,docs in [('base',base),('plan',selected)]:
                answer,p=span.answer(q,'\n\n'.join(docs))
                row[name+'_em']=int(normalize(answer) in set(map(normalize,r['refs'])))
                row[name+'_f1']=word_f1(answer,r['refs'])
            print(json.dumps(row),file=f,flush=True)
            if j%25==0:print('eval',j,flush=True)


if __name__=='__main__':
    run()

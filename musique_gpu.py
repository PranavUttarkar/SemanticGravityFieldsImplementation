"""Run a locked, same-reader 4M comparison on questions outside graph fitting."""
import json,re,sys,time,subprocess
from pathlib import Path
from contextlib import closing
import numpy as np
import torch
from setup_data import download,REV
from musique_trial import prepare
from musique_graph import search
from page_trial import LearnedPages,normalize
from doc_memory import BM25
from span_trial import word_f1
from clean import digest
from gemma import Gemma
from xgboost import XGBClassifier
from hybrid import retained
from reuse import clock


def bm_rank(store,q,n):
    terms=list(dict.fromkeys(re.findall(r'\w{2,}',q.lower())))[:64]
    sql=' OR '.join('"'+t+'"' for t in terms)
    return [s for s, in store.db.execute('SELECT text FROM docs WHERE docs MATCH ? ORDER BY rank LIMIT ?',(sql,n))] if sql else []


def render(model,docs):
    # Identical prompt and per-passage cap for all retrieval policies.
    return [token for doc in docs for token in model.ids(doc+'\n\n')[:180]]


def run():
    for f in ['tokenizer.json','config.json','model.safetensors']:
        download(f'https://huggingface.co/google/gemma-4-E2B-it/resolve/{REV}/{f}', '.models/gemma/'+f)
    # Only public corpus material enters the index.
    data=Path('.models/RULER/scripts/data/synthetic/json')
    download('https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json',data/'squad.json')
    download('https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json',data/'hotpotqa.json')
    body,n,cases=prepare()
    source=digest(body)
    assert source=='a01342761e8748695ca923b13e50f4c107c788344bd62fab009d485269eb96fd'
    model=Gemma(device='cuda')
    classifier=XGBClassifier()
    classifier.load_model('weights/musique_graph.json')
    head=model.ids('<bos><|turn>user\nUse the passages to answer the question with the shortest complete answer. Follow relationships across passages.\n')
    with closing(LearnedPages(body)) as store,closing(BM25(body)) as bm,open('/kaggle/working/musique_gpu.jsonl','w') as f:
        with torch.inference_mode():
            for j,case in enumerate(cases[800:920]):
                q,refs,gold=case['q'],case['refs'],set(case['gold'])
                methods=['bm','linked','graph']
                for arm in methods[j%3:]+methods[:j%3]:
                    start=clock()
                    if arm=='bm':
                        docs=bm_rank(bm,q,4)
                    elif arm=='linked':
                        docs=[s for s,_ in store.select(q)[:4]]
                    else:
                        pool,x=search(store,q)
                        score=classifier.predict_proba(x)[:,1]
                        docs=[pool[i] for i in np.argsort(-score,kind='stable')[:4]]
                    lookup=clock()-start
                    evidence=render(model,docs)
                    tail=head+evidence+model.ids('\nQuestion: '+q+'<turn|>\n<|turn>model\n')
                    before=torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    cache=model.cache(full=True)
                    ans=model.generate(cache,tail,64)
                    total=clock()-start
                    row=dict(id=case['id'],source=source,actual=n,method=arm,
                             required=len(gold),support=int(gold<=set(docs)),recall=len(gold&set(docs))/len(gold),
                             em=int(normalize(ans) in set(map(normalize,refs))),f1=word_f1(ans,refs),
                             input_tokens=len(tail),evidence=len(evidence),lookup=lookup,total=total,
                             active=retained(cache),peak_delta=torch.cuda.max_memory_allocated()-before,
                             disk=(bm.disk if arm=='bm' else store.disk+(Path('weights/musique_graph.json').stat().st_size if arm=='graph' else 0)))
                    print(json.dumps(row),file=f,flush=True)
                    del cache
                if j%10==0:print(j,flush=True)


if __name__=='__main__':
    run()

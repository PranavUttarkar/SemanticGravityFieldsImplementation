"""Read the exact evidence shown to Gemma on previously logged 4M questions."""
from contextlib import closing
import json,sys,time,hashlib
from pathlib import Path
import numpy as np
from utility_data import ROOT,fetch
from utility_ceiling import read
from page_trial import digest,normalize,LearnedPages,rank,render,reveal,metrics
from collections import Counter


class Span:
    def __init__(self):
        from tokenizers import Tokenizer
        import onnxruntime as ort
        for f in ['tokenizer.json','onnx/model_quantized.onnx']:
            fetch('Xenova/distilbert-base-cased-distilled-squad/resolve/bdbb0a5e9c617c3c7ea9f3cbaf2be3ad871bcd7d/'+f,ROOT/'span'/f)
        self.tok = Tokenizer.from_file(str(ROOT/'span/tokenizer.json'))
        self.tok.enable_truncation(max_length=512,strategy='only_second',stride=96)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.m = ort.InferenceSession(str(ROOT/'span/onnx/model_quantized.onnx'),opts,providers=['CPUExecutionProvider'])

    def answer(self,q,text):
        seq = self.tok.encode(q,text)
        results = []
        for x in [seq]+seq.overflowing:
            ids = np.array([x.ids],np.int64)
            start,end = self.m.run(None,dict(input_ids=ids,attention_mask=np.ones_like(ids)))
            ix = np.flatnonzero(np.array(x.sequence_ids,dtype=object)==1)
            if not len(ix):
                continue
            score = start[0,ix][:,None]+end[0,ix][None,:]
            width = ix[None,:]-ix[:,None]
            score[(width<0)|(width>=30)] = -np.inf
            i,j = np.unravel_index(score.argmax(),score.shape)
            a,b = x.offsets[ix[i]][0],x.offsets[ix[j]][1]
            results.append((float(score[i,j]),float(np.exp(score-score[i,j]).sum()),text[a:b]))
        if not results:
            return '',0.
        best,_,answer = max(results)
        return answer,1/sum(z*np.exp(s-best) for s,z,_ in results)


def word_f1(s,refs):
    a = normalize(s).split()
    def one(ref):
        b = normalize(ref).split()
        return 2*sum((Counter(a)&Counter(b)).values())/max(1,len(a)+len(b))
    return max(map(one,refs),default=0.)


def run():
    from support_check import Tokens
    from shared_qa import corpus
    tok = Tokens()
    model = Span()
    model.answer('Where is the city?','The city is in Brazil.')
    with open('results/span_trial.jsonl','w') as f:
        for second in (True,False):
            cache = Path('runs/secondcache.json' if second else 'runs/pagecache.json')
            if cache.exists():
                body,n,c = json.loads(cache.read_text())
            else:
                body,n,c = corpus(tok,44183591 if second else 578613)
            sha = digest(body)
            records = read('control_examples') if second else [r for r in read('unified_budget') if r['method']=='adaptive']
            with closing(LearnedPages(body)) as store:
                questions = reveal(set(map(tuple,c)),second=second)
                assert len(questions)==len(records)
                for j,(r,(q,refs,gold)) in enumerate(zip(records,questions)):
                    assert r['source']==sha and r['question_hash']==digest(q) and r['actual']==n
                    hits = rank(store,q,'examples')
                    ids = render(tok,hits)
                    assert len(ids)==r['evidence'] and int(gold<=set(hits))==r['support']
                    start = time.perf_counter()
                    s,p = model.answer(q,tok.tok.decode(ids))
                    ms = (time.perf_counter()-start)*1000
                    out = dict(id=digest(q),task=r['task'],demos=second,tokens=len(ids),
                               confidence=round(p,7),ms=round(ms,4),span=metrics(s,refs)['em'],gemma=r['em'],
                               span_f1=word_f1(s,refs),gemma_f1=word_f1(r['answer'],refs))
                    print(json.dumps(out),file=f,flush=True)
                    if j%80==0:
                        print(second,j,flush=True)


def report():
    rows = read('span_trial')
    assert len({r['id'] for r in rows})==len(rows)==320
    for second in [True,False]:
        group = [r for r in rows if r['demos']==second]
        for task in ['squad','hotpot','all']:
            a = [r for r in group if r['task']==task or task=='all']
            print(second,task,len(a),round(np.median([r['ms'] for r in a]),2))
            for policy in ['gemma','span','route']:
                modes = [('span' if r['confidence']>=.5 else 'gemma') if policy=='route' else policy for r in a]
                print(policy,modes.count('gemma'),sum(r[m] for r,m in zip(a,modes)),
                      round(np.mean([r[m+'_f1'] for r,m in zip(a,modes)]),4))


if __name__=='__main__':
    if '--run' in sys.argv:
        run()
    report()

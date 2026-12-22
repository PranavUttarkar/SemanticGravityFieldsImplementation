"""Proactive context vs explicit reader choice, using only user-turn text and dates."""
from collections import Counter
from contextlib import closing
import hashlib,json,re,sys,time
from pathlib import Path
from binding_export import Core,anchors
from learned_pages import Evidence
from doc_memory import ParagraphMemory,BM25
from setup_data import download,REV


def dataset():
    path = Path('runs/lme.json')
    download('https://huggingface.co/datasets/xiaowu0162/longmemeval/resolve/main/longmemeval_s',path)
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='08d8dad4be43ee2049a22ff5674eb86725d0ce5ff434cde2627e5e8e7e117894'
    return [x for x in json.loads(path.read_text(encoding='utf8')) if x['question_type']=='knowledge-update']


def retrieve(texts,q,core):
    with closing(ParagraphMemory(texts)) as store,closing(BM25('\n\n'.join(texts))) as bm:
        start = time.perf_counter()
        lexical = bm.rank(q)
        split = time.perf_counter()
        e = Evidence(store,q)
        ids,x = e.expand(anchors)
        ranked = sorted(zip(core(x),ids),reverse=True) if ids else []
        end = time.perf_counter()
        direct = [texts[i] for _,i in ranked[:3]]
        # Retain the strongest match, then favor recent relevant material.
        pool = sorted(ranked[1:10],key=lambda pair:pair[0]+3*pair[1]/len(texts),reverse=True)
        push = [texts[i] for _,i in ranked[:1]+pool[:1]]
        # Second iteration. Reward agreement and recency among top-three hits.
        def priority(s):
            quality = sum(4-arm.index(s) for arm in (lexical,direct) if s in arm)
            return quality+2*texts.index(s)/len(texts)
        mix = sorted(dict.fromkeys(lexical+direct),key=priority,reverse=True)[:3]
        return dict(bm=lexical,core=direct,push=push,mix=mix),dict(bm=split-start,core=end-split)


def cases():
    core = Core('invented')
    for d in dataset():
        turns = [(date+' '+' '.join(turn['content'].split()),k,turn.get('has_answer',False))
                 for k,(date,session) in enumerate(sorted(zip(d['haystack_dates'],d['haystack_sessions']),key=lambda p:p[0]))
                 for turn in session if turn['role']=='user' and turn['content'].strip()]
        assert [s for s,_,_ in turns]==sorted([s for s,_,_ in turns],key=lambda s:s[:22])
        texts = [s for s,_,_ in turns]
        hits,cost = retrieve(texts,d['question'],core)
        gold = [(s,k) for s,k,ok in turns if ok]
        latest = max((k for _,k in gold),default=-1)
        stats = {}
        for name,docs in hits.items():
            new = any(s in docs and k==latest for s,k in gold)
            old = any(s in docs and k<latest for s,k in gold)
            stats[name] = dict(new=int(new),stale=int(old and not new),both=int(new and old))
        yield d,hits,stats,cost


def f1(pred,ref):
    def norm(s):
        return re.findall(r'\w+',str(s).casefold())
    a,b = norm(pred),norm(ref)
    return round(2*sum((Counter(a)&Counter(b)).values())/max(1,len(a)+len(b)),5)


def run(gpu):
    if gpu:
        import torch
        from gemma import Gemma
        from reuse import clock
        for file in ['tokenizer.json','config.json','model.safetensors']:
            download(f'https://huggingface.co/google/gemma-4-E2B-it/resolve/{REV}/{file}', '.models/gemma/'+file)
        m = Gemma(device='cuda')
        def ask(prompt,limit):
            t = clock()
            cache = m.cache(full=True)
            ids = m.ids('<bos><|turn>user\n'+prompt+'<turn|>\n<|turn>model\n')
            response = m.generate(cache,ids,limit)
            return response,len(ids),round(clock()-t,4)
        ask('Hello',1)
    dest = '/kaggle/working/world_gpu.jsonl' if gpu else 'results/world_updates.jsonl'
    with open(dest,'w') as f:
        for j,(d,hits,stats,cost) in enumerate(cases()):
            q = d['question']
            row = dict(id=d['question_id'],absent=d['question_id'].endswith('_abs'),support=stats,lookup=cost)
            if gpu:
                decision,n,t = ask('Should you look up previous conversations to answer this question? Reply SEARCH or SKIP.\n'+q,5)
                row.update(search='SEARCH' in decision.upper(),decision_tokens=n,decision_time=t)
                hits['none'] = []
                order = list(hits)
                for name in order[j%len(order):]+order[:j%len(order)]:
                    evidence = '\n'.join(s[:750] for s in sorted(hits[name]))
                    ans,n,t = ask('Answer briefly using the latest relevant information. If unknown, say unknown.\nPrevious user messages:\n'+evidence+'\nQuestion: '+q,32)
                    row[name] = dict(f1=f1(ans,d['answer']),tokens=n,time=t,unknown='unknown' in ans.lower())
            print(json.dumps(row),file=f,flush=True)
            if j%10==0:
                print(j,flush=True)


if __name__=='__main__':
    run('gpu' in sys.argv)

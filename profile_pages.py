"""Windows process high-water marks for the index alone in fresh interpreters."""
from pathlib import Path
import gc,json,subprocess,sys,time
import psutil
from learned_pages import LearnedPages,model_bytes
from doc_memory import BM25


def profile(name):
    process = psutil.Process()
    assert hasattr(process.memory_info(),'peak_wset')
    stamp = {}
    def mark(label):
        gc.collect()
        s = process.memory_info()
        stamp[label] = dict(rss=s.rss,peak=s.peak_wset,private=s.private)
    mark('empty')
    path = Path('runs/profile_text.txt')
    body = path if name=='stream' else path.read_text(encoding='utf8')
    mark('body')
    start = time.perf_counter()
    store = (BM25 if name=='bm25' else LearnedPages)(body)
    elapsed = time.perf_counter()-start
    mark('built')
    del body
    mark('released')
    questions = json.loads(Path('runs/profile_queries.json').read_text())
    start = time.perf_counter()
    for q in questions:
        if name=='bm25':
            store.rank(q)
        else:
            store.select(q,width=32 if name=='stream' else int(name))
    query = (time.perf_counter()-start)/len(questions)
    mark('after')
    print(json.dumps(dict(method=name,times=stamp,index=store.disk+(model_bytes() if name!='bm25' else 0),
                          setup=elapsed,lookup=query)))
    store.close()


if __name__=='__main__':
    if len(sys.argv)>1:
        profile(sys.argv[1])
    else:
        from clean import digest
        from page_trial import corpus,reveal
        from support_check import Tokens
        cache = Path('runs/pagecache.json')
        if cache.exists():
            body,n,c = json.loads(cache.read_text())
            chosen = set(map(tuple,c))
        else:
            body,n,chosen = corpus(Tokens())
        assert digest(body)==json.loads(Path('results/unified_pages.jsonl').read_text().splitlines()[0])['source']
        Path('runs').mkdir(exist_ok=True)
        Path('runs/profile_text.txt').write_bytes(body.encode())
        Path('runs/profile_queries.json').write_text(json.dumps([q for q,_,_ in reveal(chosen)]))
        with open('results/profile_stream.jsonl','x') as f:
            for method in ('bm25','32','8','stream'):
                out = subprocess.check_output([sys.executable,__file__,method],text=True)
                print(out.strip(),file=f,flush=True)

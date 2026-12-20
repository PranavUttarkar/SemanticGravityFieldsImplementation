"""CPU-only comparison of candidate retrieval. No language-model scores here."""
import json
import statistics
import time
from clean import digest
from fanout import ledger,reveal
from packed import Packed,ExactPages
from reader import Reader
from transfer import links,questions


def main():
    model = Reader()
    for name,gen,ask,seed in [('parcel',ledger,reveal,1856301),('links',links,questions,7540121)]:
        body,actual = gen(model,4194304,seed)
        stores = []
        for cls in [ExactPages,Packed]:
            start = time.perf_counter()
            store = cls(body)
            stores.append((store,time.perf_counter()-start))
        tests = [q for offset in range(16) for q in ask(body,seed+offset)]
        assert len({q for q,_ in tests})==len(tests)
        result = [[],[]]
        for i,(query,refs) in enumerate(tests):
            for j in (i%2,1-i%2):
                store,build = stores[j]
                start = time.perf_counter()
                ids = store.retrieve(model,query,depth=2)
                elapsed = time.perf_counter()-start
                context = model.tok.decode(ids)
                result[j].append((ids,elapsed,all(r in context for r in refs),store.reads))
        for j,(store,build) in enumerate(stores):
            data = result[j]
            times = sorted(r[1] for r in data)
            print(json.dumps(dict(task=name,source=digest(body),seed=seed,actual=actual,
                                  trials=len(data),method=type(store).__name__,build=build,
                                  disk=store.disk,median=statistics.median(times),p95=times[121],
                                  same=sum(a[0]==b[0] for a,b in zip(*result)),
                                  support=sum(r[2] for r in data),mean_pages=statistics.mean(r[3] for r in data))))
            store.close()


if __name__=='__main__':
    main()

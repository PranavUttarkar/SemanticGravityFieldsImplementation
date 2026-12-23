"""Check whether a cutoff calibrated on 64 unlabeled queries can be used online."""
import json,time
from pathlib import Path
import numpy as np
from utility import cases,Reader,match,bank,prompt,clean
from utility_data import dialogue
from utility_policy import load


def test():
    samples = list(cases('dream',576))
    reference = load('base','dream')
    cutoff = np.median([r[0]['x'][8] for r in samples[:64]])
    # Rebuild the same store so both paths pay for retrieval on every item.
    from utility import digest
    docs = sorted({clean(' '.join(lines)) for lines,_,_ in dialogue() if clean(' '.join(lines))})
    db = bank([s for s in docs if int(digest('bank91'+s)[:8],16)/2**32<.65])
    reader = Reader('base')
    reader('warm up',3)
    with Path('results/utility_online.jsonl').open('w') as f:
        for j,(row,q,opts,y,_) in enumerate(samples[64:],64):
            record = dict(id=row['id'])
            for method in (['always','gate'] if j%2 else ['gate','always']):
                begin = time.perf_counter_ns()
                doc,x,source = match(db,q,opts)
                deliver = method=='always' or x[8]>cutoff
                z,n = reader(prompt(q,opts,doc if deliver else ''),len(opts))
                us = (time.perf_counter_ns()-begin)//1000
                ok = int(y==z.argmax())
                ref = reference[j]
                assert ref['id']==row['id'] and digest(source)==ref['candidate']
                assert ok==ref['on' if deliver else 'off']['ok']
                record[method] = dict(ok=ok,deliver=bool(deliver),us=us,tokens=n)
            print(json.dumps(record),file=f,flush=True)
    db.close()


def report():
    rows = list(map(json.loads,Path('results/utility_online.jsonl').read_text().splitlines()))
    assert len(rows)==512
    for name in ['always','gate']:
        print(name,*[sum(r[name][k] for r in rows) for k in ['ok','deliver','tokens','us']],
              np.percentile([r[name]['us'] for r in rows],[50,95]))
    from utility_transfer import interval
    print('accuracy gap',interval(np.array([[r['gate']['ok']-r['always']['ok'] for r in rows]])))


if __name__=='__main__':
    import sys
    if '--run' in sys.argv:
        test()
    report()

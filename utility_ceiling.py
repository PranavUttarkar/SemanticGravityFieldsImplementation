"""How much could perfect evidence-width decisions recover at 4M?"""
from pathlib import Path
from collections import Counter
import json,numpy as np


def read(name):
    return [json.loads(s) for s in Path('results',name+'.jsonl').read_text().splitlines()]


def paired():
    first = read('unified_budget')
    def arm(name):
        rows = [r for r in first if r['method']==name]+read('second_'+name)
        assert len(set(r['question_hash'] for r in rows))==len(rows)==320
        return sorted(rows,key=lambda r:r['question_hash'])
    full,trim = arm('linked'),arm('adaptive')
    assert all(a['question_hash']==b['question_hash'] and a['source']==b['source'] and
               a['actual']==b['actual'] and abs(a['actual']-4194304)<5000 for a,b in zip(full,trim))
    for k in ('em','score','evidence','total','active','peak_delta'):
        a,b = [np.array([r[k] for r in rows]) for rows in (full,trim)]
        ci = np.quantile(np.random.default_rng(29).choice(b-a,(10000,len(a))).mean(1),[.025,.975])
        print(k,a.mean(),b.mean(),(b>a).sum(),(b<a).sum(),ci)
    print('oracle correct',sum(max(a['em'],b['em']) for a,b in zip(full,trim)))
    gpu = [r for r in read('world_gpu') if not r['absent']]
    from world_report import paired as interval
    print('gpu push vs bm',interval([r['push']['f1'] for r in gpu],[r['bm']['f1'] for r in gpu]))
    for name in ('bm','push'):
        print(name,np.mean([r[name]['time']+r['lookup']['bm' if name=='bm' else 'core'] for r in gpu]))


def audit():
    from page_trial import reveal,rank,normalize,digest,LearnedPages,render
    from support_check import Tokens
    from contextlib import closing
    cache = Path('runs/secondcache.json')
    if cache.exists():
        body,n,c = json.loads(cache.read_text(encoding='utf8'))
    else:
        from shared_qa import corpus
        body,n,c = corpus(Tokens(),44183591)
    model = Tokens()
    source = digest(body)
    observations = read('control_examples')
    with closing(LearnedPages(body)) as store,open('results/utility_visibility.jsonl','w') as f:
        questions = reveal(set(map(tuple,c)),second=True)
        assert len(questions)==len(observations)==240
        for r,(q,refs,gold) in zip(observations,questions):
            assert r['source']==source and n==r['actual'] and r['question_hash']==digest(q)
            hits = rank(store,q,'examples')
            ids = render(model,hits)
            assert len(ids)==r['evidence'] and (gold<=set(hits))==r['support']
            refs = set(filter(None,map(normalize,refs)))
            def visible(text):
                haystack = ' '+normalize(text)+' '
                return int(any(' '+ref+' ' in haystack for ref in refs))
            def f1(ref):
                pred = normalize(r['answer']).split()
                ref = ref.split()
                return 2*sum((Counter(pred)&Counter(ref)).values())/max(1,len(pred)+len(ref))
            row = dict(id=digest(q),task=r['task'],support=r['support'],em=r['em'],
                       boolean=bool(refs and refs<={'yes','no'}),uncut=visible('\n'.join(hits)),
                       shown=visible(model.tok.decode(ids)),f1=max(map(f1,refs),default=0))
            print(json.dumps(row),file=f)


def report():
    rows = read('utility_visibility')
    for task in ('squad','hotpot'):
        g = [r for r in rows if r['task']==task]
        print(task,len(g),sum(r['em'] for r in g),round(np.mean([r['f1'] for r in g]),4))
        print('misses',Counter('boolean' if r['boolean'] else 'visible' if r['shown'] else
                               'clipped' if r['uncut'] else 'absent' for r in g if not r['em']))


if __name__=='__main__':
    import sys
    paired()
    if '--run' in sys.argv:
        audit()
    report()

"""Check normalized question overlap. Evaluator only, never called by the reader."""
from pathlib import Path
import json
import fit_pages
from audit_unified import inputs
from learned_pages import clean_question
from page_trial import reveal,normalize,corpus,digest
from support_check import Tokens


def read(name,seed):
    path = Path('runs',name+'cache.json')
    if path.exists():
        return set(map(tuple,json.loads(path.read_text())[2]))
    return corpus(Tokens(),seed)[2]


def check():
    train = {normalize(q) for q,_ in fit_pages.corpus()[1]}
    c1,c2 = read('page',578613),read('second',44183591)
    print('corpus sizes and overlap',len(c1),len(c2),len(c1&c2))
    groups = {}
    excluded = set()
    for name,opts in [('dev',{'dev':True}),('gpu',{}),('support',{'large':True}),('second',{'second':True})]:
        cases = reveal(c2 if name=='second' else c1,**opts)
        if name=='dev':
            excluded.update(digest(q) for q,_,_ in cases)
        groups[name] = {normalize(q) for q,_,_ in cases}
        assert len(groups[name])==len(cases)
    for name in ['cascade','repeat']:
        qs = [d['input'].rpartition('\n')[-1] for t in ('qa_1','qa_2')
              for d in map(json.loads,inputs(name,t).open(encoding='utf8'))]
        if name=='repeat':
            excluded.update(map(digest,qs))
        groups[name] = {normalize(clean_question(q)) for q in qs}
        assert len(groups[name])==10
    assert excluded==set(Path('weights/excluded.txt').read_text().splitlines())
    done = {'train':train}
    for name,group in groups.items():
        print(name,len(group),{k:len(v&group) for k,v in done.items()})
        assert not train&group
        if name in ('gpu','support','second'):
            assert all(not group&v for v in done.values())
        done[name] = group


if __name__=='__main__':
    check()

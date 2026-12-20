"""Audit reported results without regenerating prompts or re-running Gemma."""
from pathlib import Path
import json
from statistics import mean,median
from reference import rows,score


def load(name):
    path = Path('results')/('million_'+name+'.jsonl')
    return list(map(json.loads,path.read_text(encoding='utf8').splitlines()))


def identity(r):
    return r['length'],r['task'],r['index']


def keyed(data):
    out = {identity(r):r for r in data}
    assert len(out)==len(data)
    return out


def run():
    official = keyed([r for r in rows() if r['length']>=1048576])
    focus = keyed(load('focus'))
    parity = keyed(load('parity'))
    assert len(focus)==195 and focus.keys()==official.keys()==parity.keys()
    matched = set()
    for k,r in focus.items():
        assert r['brief'] and r['method']=='focus'
        assert parity[k]['same'] and parity[k]['input_sha256']==r['input_sha256']
        ref = official[k]
        assert r['matched']==(r['input_sha256']==ref['input_sha256'])
        if r['matched']:
            matched.add(k)
            assert score(k[1],r['answer'],ref['reference'])==r['score']
    assert len(matched)==120
    disk = keyed(load('disk'))
    assert len(disk)==39
    for k,r in disk.items():
        assert r['same'] and k[2]==0 and r['input_sha256']==focus[k]['input_sha256']
    for n in (1048576,2097152,4194304):
        same = sorted(k for k in matched if k[0]==n)
        alt = sorted(k for k in focus if k[0]==n and k not in matched)
        assert len(same)==40 and len(alt)==25
        print(n,'matched / published matched / variant / mixed',
              *[round(100*mean(data[k]['score'] for k in keys),2)
                for data,keys in [(focus,same),(official,same),(focus,alt),(focus,same+alt)]])
    lean = load('lean')
    arms = {}
    expected = {k for k in matched if k[0]==4194304}
    for arm in ('plain','focus'):
        rs = keyed([r for r in lean if r['method']==arm])
        arms[arm] = rs
        assert rs.keys()==expected
        seconds = []
        for k,r in rs.items():
            assert r['lean'] and r['brief'] and r['matched'] and r['prompt_tokens']<=896
            assert r['input_sha256']==official[k]['input_sha256']
            assert score(k[1],r['answer'],official[k]['reference'])==r['score']
            t = r['timings']
            seconds.append(r['retrieval_s']+(t['prompt_ms']+t['predicted_ms'])/1000)
        print(arm,'score / total seconds / median seconds / total prompt tokens',
              round(mean(r['score'] for r in rs.values())*100,2),
              round(sum(seconds),2),round(median(seconds),2),
              sum(r['prompt_tokens'] for r in rs.values()))
    assert len(lean)==80
    deltas = [arms['focus'][k]['score']-arms['plain'][k]['score'] for k in expected]
    print('focus wins / ties / losses',sum(d>0 for d in deltas),deltas.count(0),sum(d<0 for d in deltas))


if __name__=='__main__':
    run()

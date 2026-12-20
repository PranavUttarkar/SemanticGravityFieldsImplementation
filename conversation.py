"""Replay prior user messages only. This is retrieval coverage, not QA accuracy."""
import csv
import gzip
import io
import json
import re
import tempfile
from pathlib import Path

from orbital import Orbit
from reference import ROOT, archive

STOP = set("""a am an and are as at be been but by can did do does for from had has have
he her his how i if in is it its know me my of on or our she so that the their them
there they this to us was we were what when where which who with you your""".split())


def transcript():
    with archive() as z:
        root = ROOT+'conversations/deep4y_thinking_off/'
        labels = csv.DictReader(io.StringIO(z.read(root+'questions_scored.csv').decode()))
        questions = {int(r['chat_turn']):r for r in labels}
        mapping = {r['chat_turn']:r for r in map(json.loads,z.open(root+'turn_map.jsonl'))}
        with gzip.open(z.open(root+'transcript.md.gz'),'rt',encoding='utf8') as lines:
            user = None
            for line in lines:
                header = re.fullmatch(r'## Turn (\d+)\s*',line)
                if header:
                    turn = int(header[1])
                elif line.strip()=='**User:**':
                    user = []
                elif line.strip()=='**Assistant:**' and user is not None:
                    if not mapping[turn]['repair']:
                        yield turn, ''.join(user).strip(), questions.get(turn)
                    user = None
                elif user is not None:
                    user.append(line)


def retrieval(orbit, query, turn, method):
    if method!='raw':
        query = ' '.join(w for w in re.findall(r'\w+',query.lower()) if w not in STOP)
    candidates = orbit.pick(query, turn-1, count=32 if method=='recent' else 4)
    if method=='recent':
        # Recency heuristic operates only on candidate texts and their positions.
        def adjusted(item):
            i,(s,_) = item
            pos = orbit.db.execute('SELECT pos FROM facts WHERE body=?',(s,)).fetchone()
            age = turn-pos[0] if pos else 0
            return i + min(12, age/180)
        candidates = [c for _,c in sorted(enumerate(candidates),key=adjusted)]
    return [s for s,_ in candidates[:4]]


def main():
    methods = ['raw','content','recent']
    with tempfile.TemporaryDirectory() as folder:
        o = Orbit(Path(folder)/'facts.sqlite')
        results = {method:[] for method in methods}
        for turn, text, label in transcript():
            if label:
                for method in methods:
                    records = retrieval(o, text, turn, method)
                    def hit(field,n):
                        material = ' '.join(records[:n]).casefold()
                        return any(x.casefold() in material for x in label[field].split('|') if x)
                    results[method].append((hit('accepted',1),hit('accepted',4),
                                            hit('competing_value_listed',4)))
            else:
                o.write(text,turn)
        o.close()
        for method, values in results.items():
            assert len(values)==424
            for split, subset in [('first_half',values[:212]),('second_half',values[212:]),('all',values)]:
                top,any4,wrong = map(sum,zip(*subset))
                print(json.dumps(dict(method=method,split=split,n=len(subset),top1=top,top4=any4,
                                      competitor4=wrong)))


if __name__=='__main__':
    main()

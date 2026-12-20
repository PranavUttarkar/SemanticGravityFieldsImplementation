"""Bounded query-local expansion via rare shared terms, with no domain grammar."""
import re
from clean import shortlist


def words(text):
    return set(re.findall(r'\w{2,}',text.casefold()))


def expand(db,question,model,budget):
    base=shortlist(db,question,model,budget)
    q=words(question)
    if not q:
        return []
    # Ignore near-duplicates of a long question, such as worked examples.
    def echo(t):
        return len(q)>=8 and len(words(t)&q)>=.75*len(q)
    focus=q.copy()
    for t,_ in base:
        if echo(t):
            focus-=words(t)
    sources=[r for r in base if not echo(r[0]) and words(r[0])&focus]
    if len(sources)!=1 or len(model.ids(sources[0][0]))>32:
        return base
    body,ctx=sources[0]
    pos=db.execute('SELECT max(pos) FROM corpus WHERE text=?',(body,)).fetchone()[0]
    kept={pos:(body,ctx)}
    budget-=len(model.ids(body))
    queue=[body]
    visited=set(q)
    while queue and len(kept)<8:
        text=queue.pop(0)
        terms=words(text)-visited
        visited.update(terms)
        for w in sorted(terms):
            linked=db.execute('SELECT pos,text,context FROM corpus WHERE corpus MATCH ? '
                              'ORDER BY pos LIMIT 4',('"'+w+'"',)).fetchall()
            if len(linked) not in (2,3):
                continue
            for p,t,c in linked:
                if p in kept or echo(t):
                    continue
                cost=len(model.ids(t))
                if cost<=budget and len(kept)<8:
                    kept[p]=(t,c)
                    budget-=cost
                    queue.append(t)
    return [kept[p] for p in sorted(kept)] if len(kept)>1 else base

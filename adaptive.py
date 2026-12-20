"""Choose a representation by document statistics at ingestion, before any query."""
import math
import re
from collections import Counter

from hybrid import Index
from recurrence import recurrence


class Adaptive:
    def __init__(self,body,robust=False):
        self.robust = robust
        self.header = body[:125]
        self.view = ''
        self.db = None
        self.kind = 'index'
        self.disk = 0
        self.sketch = 0
        if re.search(r'(?m)^[^\n]{65536}',body):
            self.sketch = (2<<21) if robust else 1<<25
            samples = recurrence(body,bits=21,dual=True) if robust else recurrence(body,bits=25)
            self.kind = 'recurrent'
            self.view = '\n'.join(s for _,s in samples)
            self.db = Index(body)
        elif body.count('\n\n')>100:
            self.kind = 'paragraph'
            lines = dict.fromkeys(s.strip() for s in body.splitlines() if len(s)>60)
            self.db = Index('\n\n'.join(lines),paragraphs=True)
        else:
            self.db = Index(body)
        if self.db:
            self.disk = self.db.disk
        self.preview = self.db.preview if self.db else self.view[:4000]
        self.n = self.db.n if self.db else 1
        self.samples_bytes = len(self.header.encode())+len(self.view.encode())

    def retrieve(self,model,q):
        if self.view:
            terms = re.findall(r'\w+(?:-\w+)*',q.lower())
            if self.robust:
                terms = [a+' '+b for a,b in zip(terms,terms[1:]) if len(a)+len(b)>=9] + [w for w in terms if len(w)>=12]
            for term in terms:
                if len(term)<4 or term in self.header.lower():
                    continue
                hits = self.db.db.execute('SELECT body FROM doc WHERE doc MATCH ? LIMIT 9',('"'+term+'"',)).fetchall()
                # A verbatim copy of the query in a worked example is not evidence.
                if self.robust:
                    hits = [row for row in hits if q.casefold() not in row[0].casefold()]
                if 0<len(hits)<=8:
                    return self.db.retrieve(model,q,768)
            return model.ids(self.header+'\n'+self.view)[:1320]
        if self.kind!='paragraph':
            return self.db.retrieve(model,q,576)
        # Weight subject words, first mentions and distinct lexical coverage.
        db = self.db.db
        terms = dict.fromkeys(re.findall(r'\w{3,}',q))
        weights = {}
        for i,w in enumerate(terms):
            stat = db.execute('SELECT doc FROM vocab WHERE term=?',(w.lower(),)).fetchone()
            if stat and stat[0]<self.n*.25:
                weights[w.lower()] = math.log(self.n/stat[0])*(2.5 if w[0].isupper() and i>1 else 1)
        if not weights:
            return self.db.retrieve(model,q,768)
        query = ' OR '.join('"'+w+'"' for w in weights)
        def rank(text):
            words = re.findall(r'\w+',text.lower())
            count = Counter(words)
            return sum(v*(min(count[w],3)**.5 + 1.1*(w in words[:22])) for w,v in weights.items())
        ranked = sorted((s for s, in db.execute('SELECT body FROM doc WHERE doc MATCH ? ORDER BY rank LIMIT 100',
                                                  (query,))),key=rank,reverse=True)
        tokens = model.ids(self.header+'\n')
        for s in ranked[:4]:
            tokens.extend(model.ids(s+'\n\n')[:256])
        return tokens

    def close(self):
        if self.db:
            self.db.close()

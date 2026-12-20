"""Optional two-hop retrieval for corpora with explicit article titles."""
import re


def passages(body, question, model, capacity):
    # Read only the source document. This offline diagnostic builds a title
    # index in RAM, so it is not part of the bounded streaming implementation.
    docs = {}
    for section in re.split(r'(?m)^Document \d+:\n',body)[1:]:
        title, _, article = section.partition('\n')
        if not article.strip() or len(title)>90:
            continue
        title = re.sub(r' \([^()]*\)$','',title.strip())
        if len(title.split())>=2:
            docs.setdefault(title,article.split('\n')[0])
    def matches(text):
        return [t for t in docs if re.search(r'(?<!\w)'+re.escape(t)+r'(?!\w)',text)]
    seeds = matches(question)
    if not 1<=len(seeds)<=2:
        return []
    if len(seeds)==1:
        links=[t for t in matches(docs[seeds[0]][:350]) if t not in seeds]
        if len(links)!=1:
            return []
        seeds.extend(links)
    out=[]
    for i,title in enumerate(seeds):
        text=docs[title]
        budget=capacity//(len(seeds)-i)
        if i==0:
            text=re.split(r'(?<=[.!?])\s+(?=[A-Z])',text,maxsplit=1)[0]
        ids=model.ids(text)
        if len(ids)>budget:
            text=model.tok.decode(ids[:budget])
        if not text or len(model.ids(text))>budget:
            return []
        capacity-=len(model.ids(text))
        out.append((text,''))
    return out

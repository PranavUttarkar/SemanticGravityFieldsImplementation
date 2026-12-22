"""Learn an optional filing label from the opening of a record, without questions."""
import re
from learned_pages import Trees,terms

TOKEN = re.compile(r'\w+')
MAX = 10


def features(text):
    matches = list(TOKEN.finditer(text[:256]))[:MAX+2]
    def info(j):
        if j<0 or j>=len(matches):
            return [0]*10
        m = matches[j]
        w = m[0]
        sep = text[m.end():matches[j+1].start() if j+1<len(matches) else m.end()+1]
        return [w[0].isupper(),w.isupper(),w.isdigit(),len(w),w.istitle(),sep==' ',
                '(' in sep,',' in sep,'.' in sep,'"' in sep]
    rows,labels = [],[]
    for j,m in enumerate(matches[:MAX]):
        rows.append([j,m.end(),*(v for k in range(j-1,j+3) for v in info(k))])
        labels.append(text[:m.end()])
    return rows,labels


def train():
    from fit_pages import corpus,fit
    docs,_ = corpus()
    x,y = [],[]
    for d in docs:
        title,sep,text = d.partition('\n')
        if not sep:
            continue
        rows,labels = features(text)
        x.extend(rows)
        y.extend(int(terms(s)==terms(title)) for s in labels)
    fit('catalog',x,y)


def label_records(records):
    """Return an optional prefix copied from each body, never a generated fact."""
    import itertools
    stream = iter(records)
    predict = Trees('catalog')
    while batch:=list(itertools.islice(stream,128)):
        rows = []
        spans = []
        for text in batch:
            x,labels = features(text)
            spans.append((len(rows),labels))
            rows.extend(x)
        scores = predict(rows) if rows else []
        for text,(pos,labels) in zip(batch,spans):
            logits = scores[pos:pos+len(labels)]
            if labels and max(logits)>0:
                yield labels[int(logits.argmax())]+'\n'+text
            else:
                yield text


def lead(text):
    # Baseline label from consecutive initial capitalized words only.
    end = 0
    for i,m in enumerate(re.finditer(r'\w+',text[:256])):
        if i>=10 or not m[0][0].isupper() or i and text[end:m.start()]!=' ':
            break
        end = m.end()
    return text[:end]+'\n'+text if end else text



def bind(title,body):
    words = {t for t in terms(title) if len(t)>=4}
    if words.intersection(terms(body)):
        return title+'\n'+body
    return lead(body)


if __name__=='__main__':
    train()




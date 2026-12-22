"""Train from invented strings and graph edges. No external corpus or teacher."""
from contextlib import closing
from pathlib import Path
import random, string
import numpy as np
from binding_data import save
from doc_memory import ParagraphMemory
from binding import Batch,model
from learned_pages import ROOT


def generate(seed=917,size=2800,n=1800):
    r = random.Random(seed)
    def word():
        return ''.join(r.choices(string.ascii_lowercase,k=r.randint(4,10)))
    vocab = [word() for _ in range(4000)]
    names = [word().title()+' '+word().title() for _ in range(size)]
    fields = []
    links = []
    docs = []
    for i,name in enumerate(names):
        terms = r.sample(vocab,r.randint(12,36))
        fields.append(terms)
        neighbors = r.sample(range(size),r.randint(1,5))
        links.append(neighbors)
        text = terms + r.choices(vocab[:60],k=r.randint(6,32)) + [names[j] for j in neighbors]
        r.shuffle(text)
        docs.append(name+'\n'+name+' '+' '.join(text))
    pairs = []
    for _ in range(n):
        i = r.randrange(size)
        mode = r.random()
        gold = {docs[i]}
        q = r.choices(vocab[:60],k=r.randint(1,5))
        if mode<.47:
            j = r.choice(links[i])
            q += [names[i]]+r.sample(fields[i],r.randint(0,2))+r.sample(fields[j],r.randint(0,3))
            gold.add(docs[j])
        elif mode<.88:
            q += r.sample(fields[i],r.randint(2,6))
            if r.random()<.25:
                q += [names[i]]
        else:
            q += r.sample(vocab,4)
            gold.clear()
        q += r.sample(vocab,r.randint(0,4))
        r.shuffle(q)
        pairs.append((' '.join(q)+'?',gold))
    return docs,pairs


def train():
    Path('runs').mkdir(exist_ok=True)
    docs,pairs = generate()
    with closing(ParagraphMemory('\n\n'.join(docs))) as index:
        save(index,pairs,'invented')
    batch = Batch('invented')
    net = model(91)
    batch.train(net,450,len(pairs),71)
    np.savez(ROOT/'invented.npz',*[p.detach().numpy() for p in net.parameters()])


if __name__=='__main__':
    train()

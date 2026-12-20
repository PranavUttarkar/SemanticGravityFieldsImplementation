"""Repeated independent questions about one local UTF-8 file."""
import argparse
from functools import partial
from pathlib import Path
import sys
import torch
from clean import shortlist
from gemma import Gemma
from reuse import Document,clock,size
from spread import spread


def ask(doc,question,policy,limit):
    started=clock()
    branch,tail,_=doc.prepare(question,policy)
    cache_bytes=size(branch)
    prepared=clock()
    reply=doc.model.generate(branch,tail,limit)
    elapsed=clock()-started
    print(f'prepare {prepared-started:.3f}s, total {elapsed:.3f}s, '
          f'pre-answer branch {cache_bytes/1e6:.2f} MB',file=sys.stderr)
    return reply


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',type=Path)
    p.add_argument('--method',choices=('compact','prefix','rag','tail','full','field'),default='compact')
    p.add_argument('--spread',action='store_true',help='Diversify close retrieval scores across the document')
    p.add_argument('--spread-limit',type=int,choices=(4,12),default=4)
    p.add_argument('--benchmark-prompt',action='store_true',help='Use the archived Gemma system instruction')
    p.add_argument('--limit',type=int,default=128)
    p.add_argument('--question',action='append',help='Repeat for batch mode. Interactive if omitted.')
    a=p.parse_args()
    if a.limit<1 or a.limit>2048:
        p.error('Set --limit between 1 and 2048')
    if a.spread and a.method=='full':
        p.error('Full KV has no retrieval stage')
    torch.set_num_threads(5)
    text=a.file.read_text(encoding='utf8').rstrip()+'\n'
    model=Gemma(device='cuda' if torch.cuda.is_available() else 'cpu')
    head=model.ids('<bos><|turn>system\nAnswer from the document. Say if the evidence is missing.'
                   '<turn|>\n<|turn>user\n')
    if a.method=='field' or a.benchmark_prompt:
        from reuse import chat
        head=chat(model)  # matched 47-token anchor
    if a.method=='full' and len(model.ids(text))+len(head)+a.limit+128>131072:
        p.error('Outside the supported full-context range')
    start=clock()
    doc=Document(model,head,text,a.method)
    del text
    print(f'{doc.length} document tokens, setup {clock()-start:.3f}s, '
          f'reusable KV {size(doc.base)/1e6:.2f} MB',file=sys.stderr)
    try:
        def questions():
            if a.question:
                yield from a.question
            else:
                while True:
                    try:
                        q=input('Question > ')
                    except EOFError:
                        break
                    if not q.strip():
                        break
                    yield q
        for q in questions():
            if not q.strip() or len(model.ids(q))>120:
                print('Use 1–120 tokens per question.',file=sys.stderr)
                continue
            policy=partial(spread,cap=a.spread_limit) if a.spread else shortlist
            print(ask(doc,q,policy,a.limit))
    finally:
        doc.close()


if __name__=='__main__':
    main()

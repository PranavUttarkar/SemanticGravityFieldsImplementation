"""Read a local text once, then answer independent questions without retaining the body."""
import argparse
from functools import cached_property
import json
from pathlib import Path
import sys

import torch

from gemma import Gemma
from hybrid import branch,retained
from reuse import clock,feed
from memory_prompt import direct_head,evidence_prompt
from unified import Ranker,Unified

LEARNED = ('cascade','budget','multiscale','examples')
POLICIES = ('neural','coverage','lexical','fast','edge','bm25',*LEARNED)


class Reader:
    def __init__(self,model,text,policy='neural',compact=False,check_titles=False):
        if check_titles and policy not in LEARNED:
            raise ValueError('Title checks require a learned paragraph policy')
        if policy not in POLICIES:
            raise ValueError(policy)
        if not isinstance(text,Path) and not text.strip():
            raise ValueError('Empty source document')
        if compact and policy in ('coverage','edge','bm25',*LEARNED):
            raise ValueError('Compact mode is available with neural, lexical or fast retrieval')
        self.model = model
        self.policy = policy
        self.compact = compact
        start = clock()
        if policy in LEARNED:
            from learned_pages import cascade_index
            self.index = cascade_index(text,multiscale=policy=='multiscale',check_titles=check_titles)
        elif policy in ('edge','bm25'):
            from doc_memory import ParagraphMemory,BM25
            self.index = (ParagraphMemory if policy=='edge' else BM25)(text)
        else:
            mode = 'coverage' if policy=='coverage' else 'compact' if compact else True
            self.index = Unified(text,mode)
        self.prefix = model.cache(full=True)
        head = direct_head(model)
        feed(model,self.prefix,head)
        if policy=='examples' and self.index.layout=='prose':
            from memory_prompt import demo
            feed(model,self.prefix,demo(model))
        self.setup = clock()-start

    @cached_property
    def ranker(self):
        return Ranker()

    def stats(self):
        return dict(setup_s=self.setup,index_bytes=self.index.disk,prefix_bytes=retained(self.prefix),
                    preview_bytes=self.index.bytes,layout=self.index.layout,policy=self.policy)

    @torch.inference_mode()
    def ask(self,question,limit=128):
        if not question.strip() or limit<1:
            raise ValueError('Nonempty question and positive generation limit required')
        model = self.model
        start = clock()
        index = self.index
        rank = self.ranker if self.policy in ('neural','coverage') and index.layout=='prose' and not index.small else None
        if self.policy in LEARNED:
            from learned_pages import cascade_evidence
            evidence = cascade_evidence(index,model,question,adaptive=self.policy!='cascade')
        elif self.policy in ('edge','bm25'):
            evidence = index.retrieve(model,question)
        else:
            evidence = index.retrieve(model,question,rank,fast=self.policy=='fast')
        if self.policy not in LEARNED:
            evidence = evidence_prompt(model,index.layout,evidence,self.compact)
        retrieved = clock()
        cache = branch(self.prefix)
        feed(model,cache,evidence)
        answer = model.generate(cache,model.ids('\n'+question+'<turn|>\n<|turn>model\n'),limit)
        return dict(answer=answer,lookup_s=retrieved-start,total_s=clock()-start,
                    evidence_tokens=len(evidence),pages=index.reads,reranked=index.reranked,
                    active_bytes=retained(cache))

    def close(self):
        self.index.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text',type=Path,help='Local UTF-8 plain text')
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--policy',choices=POLICIES,default='neural')
    parser.add_argument('--compact',action='store_true')
    parser.add_argument('--check-titles',action='store_true',help='Treat first lines of multiline records as fallible catalog titles')
    parser.add_argument('--limit',type=int,default=128)
    args = parser.parse_args()
    if args.device=='cpu':
        torch.set_num_threads(min(torch.get_num_threads(),6))
    model = Gemma(device=args.device)
    text = args.text if args.policy in LEARNED else args.text.read_text(encoding='utf8')
    reader = Reader(model,text,args.policy,args.compact,args.check_titles)
    try:
        print(json.dumps(reader.stats()),flush=True)
        for line in sys.stdin:
            if line.strip():
                print(json.dumps(reader.ask(line.strip(),args.limit)),flush=True)
    finally:
        reader.close()


if __name__=='__main__':
    main()

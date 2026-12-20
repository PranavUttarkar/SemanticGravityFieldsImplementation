"""Interactive, batch-one Gemma session. Feed only new text and recycle the pool."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import tempfile

import torch

from field import Config
from gemma import Gemma
from orbital import Orbit, rehydrate
from reference import archive, ROOT


class Session:
    def __init__(self, model, system, directory, cfg=Config(), grouped=False):
        self.model = model
        self.system = model.ids('<bos><|turn>system\n'+system+'<turn|>\n')
        self.cfg = replace(cfg, anchor=len(self.system))
        self.cache = model.cache(self.cfg)
        self.grouped = grouped
        self.store = Orbit(Path(directory)/'session.sqlite')
        self.feed(self.system)

    def feed(self, ids, logits=False):
        if not ids:
            raise ValueError('A block needs at least one token')
        for start in range(0, len(ids), self.cfg.bridge):
            block = ids[start:start+self.cfg.bridge]
            result = self.model.feed(self.cache, block, logits and start+len(block)==len(ids))
        return result

    def clear_recall(self):
        for layer in self.cache:
            layer.pool = layer.pool[:0].clone()

    def recall(self, question):
        layer = self.cache[4]
        cutoff = layer.length - len(layer.exact) + self.cfg.anchor
        records = self.store.pick(question, cutoff)
        return rehydrate(self.model, self.cache, self.system, records, self.grouped)

    def ingest(self, text):
        # Bound the unit size even on unbroken text. Token boundaries at
        # record splits may differ from whole-document HF tokenization.
        for start in range(0,len(text),192):
            unit = text[start:start+192]
            self.feed(self.model.ids(unit))
            self.store.write(unit, self.cache[4].length)

    def ask(self, question, document=None, limit=128):
        self.clear_recall()
        if document is not None:
            self.feed(self.model.ids('<|turn>user\n'))
            for unit in document:
                self.ingest(unit)
        self.recall(question)
        if document is None:
            self.feed(self.model.ids('<|turn>user\n'))
        self.ingest(question)
        logits = self.feed(self.model.ids('<turn|>\n<|turn>model\n'), logits=True)
        response = []
        for _ in range(limit):
            token = int(logits.argmax())
            if token in (1,106):
                break
            response.append(token)
            logits = self.feed([token], logits=True)
        self.feed(self.model.ids('<turn|>\n'))
        return self.model.tok.decode(response)

    def close(self):
        self.store.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--document', type=Path)
    p.add_argument('--limit', type=int, default=128)
    p.add_argument('--grouped', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(6)
    with archive() as z:
        system = json.loads(z.read(ROOT+'system_prompts.json'))['ruler_and_deep4y']['text']
    model = Gemma(device='cuda' if torch.cuda.is_available() else 'cpu')
    with tempfile.TemporaryDirectory() as directory:
        session = Session(model,system,directory,grouped=args.grouped)
        try:
            while True:
                try:
                    question = input('User > ')
                except EOFError:
                    break
                if not question:
                    break
                if args.document:
                    with args.document.open(encoding='utf8') as f:
                        reply = session.ask(question, iter(lambda:f.readline(192),''), args.limit)
                    args.document = None
                else:
                    reply = session.ask(question,limit=args.limit)
                print(reply, flush=True)
        finally:
            session.close()


if __name__=='__main__':
    main()

"""Isolate one global field. Synthetic KV, no model or quality measurement."""
import argparse
import json
import time
import torch
from field import Field, Config


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tokens', type=int, default=4194304)
    args = p.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(3)
    c = Config()
    d = 512
    field = Field(c, torch.empty(0,2,d,dtype=torch.bfloat16))
    freq = torch.zeros(256)
    freq[:64] = 1e6 ** (-torch.arange(64)/256)
    keep = torch.ones(c.bridge, dtype=torch.bool)
    table = torch.randn(1024,2,d).bfloat16()
    queries = torch.randn(8,1,d).bfloat16()
    start = time.monotonic()
    # Bounded set of source vectors with both repeated and dissimilar items.
    for offset in range(0, args.tokens, c.bridge):
        n = min(args.tokens-offset, c.bridge)
        kv = table[torch.randint(len(table), (n,))]
        _, pos, q, _ = field.read(kv, keep[:n], queries, freq)
        if field.length & (field.length-1) == 0 or field.length==args.tokens:
            assert field.mass.sum().item()+len(field.exact)==field.length
            assert field.pos.isfinite().all() and field.gist.isfinite().all()
            assert pos.min()>=0 and q.max()<=c.anchor+c.span
            assert len(field.gist)<=c.wells and len(field.exact)<c.anchor+c.window+c.bridge
            print(json.dumps(dict(tokens=field.length, wells=len(field.mass),
                                  exact=len(field.exact), bytes=field.nbytes(),
                                  last_position=q.max().item(),
                                  seconds=round(time.monotonic()-start,3))),flush=True)


if __name__=='__main__':
    main()

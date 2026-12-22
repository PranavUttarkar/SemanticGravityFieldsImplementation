"""Fixed-window sink prefill. Reuse CUDA kernels only after RoPE positions stabilize."""
import torch
from hybrid import branch
from reuse import feed


@torch.inference_mode()
def prefill(model,cache,ids,block=128):
    if len(ids)<4096 or not torch.cuda.is_available():
        return feed(model,cache,ids)
    assert block==128 and all(f.length==0 and f.mode in ('field','local')
                              and not f.cfg.wells and f.cfg.span==1024 for f in cache)
    warm = 2048
    feed(model,cache,ids[:warm])
    # The keep mask only gates compression into wells, which are disabled here.
    data = torch.tensor(ids,device=model.device)
    slot = data[warm:warm+block].clone()
    keep = torch.ones_like(slot,dtype=torch.bool)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            probe = branch(cache)
            model.feed_tensor(probe,slot,keep,False)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    fixed = branch(cache)
    for f in fixed:
        f.exact = f.exact.clone()
    try:
        with torch.cuda.graph(graph):
            out = branch(fixed)
            model.feed_tensor(out,slot,keep,False)
            for src,dst in zip(out,fixed):
                dst.exact.copy_(src.exact)
    except RuntimeError as exc:
        print('capture unavailable',str(exc)[:120],flush=True)
        return feed(model,cache,ids[warm:])
    pos = warm
    # Verify the state after four successive replays against ordinary eager prefill.
    for i in range(4):
        slot.copy_(data[pos:pos+block])
        graph.replay()
        feed(model,cache,ids[pos:pos+block])
        pos += block
        if not all(torch.equal(a.exact,b.exact) for a,b in zip(fixed,cache)):
            print('graph verification failed, using eager',flush=True)
            return feed(model,cache,ids[pos:])
    print('sink graph verified',flush=True)
    while pos+block<=len(ids):
        slot.copy_(data[pos:pos+block])
        graph.replay()
        pos += block
        if pos%524288==0:
            torch.cuda.synchronize()
            print('streamed',pos,flush=True)
    for src,dst in zip(fixed,cache):
        dst.exact = src.exact
        dst.length = pos
        dst.keep = torch.ones_like(dst.keep)
    feed(model,cache,ids[pos:])

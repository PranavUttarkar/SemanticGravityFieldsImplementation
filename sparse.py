"""Global-layer attention policies. Query heads share KV, not page choices."""
import torch
from torch.nn import functional as F


def bounds(keys, page):
    pages = keys[:len(keys)//page*page].reshape(-1,page,keys.size(-1))
    return pages.amin(1),pages.amax(1)


def quest(q, keys, values, metadata, page=16, budget=512):
    # The last incomplete/current page is always kept. Decode only.
    n = (len(keys)-1)//page
    lo,hi = metadata
    a,b = bounds(keys[len(lo)*page:n*page],page)
    lo,hi = torch.cat([lo,a]),torch.cat([hi,b])
    x = q[:,0].float()
    scores = x.clamp_min(0) @ hi.float().T + x.clamp_max(0) @ lo.float().T
    top = scores.topk(min(n,budget//page-1),dim=-1).indices
    idx = (top[:,:,None]*page+torch.arange(page,device=q.device)).flatten(1)
    idx = torch.cat((idx,torch.arange(n*page,len(keys),device=q.device).expand(len(q),-1)),1)
    return F.scaled_dot_product_attention(q[None],keys[idx][None],values[idx][None],scale=1.)


def attend(q,keys,values,mask,owner):
    if getattr(owner,'pages',None) is not None and len(keys)>512 and q.size(1)==1:
        return quest(q,keys,values,owner.pages)
    if getattr(owner,'memory',None) is not None:
        k,v,mass = owner.memory
        # Blockwise selection for the question, per-head selection during decode.
        # Prefill only runs on retrieved evidence before memory attachment.
        ranking = q[:,0].float() @ k.float().T + 0.25*mass.log()
        ids = ranking.topk(min(len(k),32),dim=-1).indices
        extra = (0.25*mass[ids].log()-3.)[:,None,:].expand(-1,q.size(1),-1)
        bias = torch.cat((mask.expand(len(q),-1,-1),extra),-1)
        def extend(a,b):
            return torch.cat((a.expand(len(q),-1,-1),b[ids]),1)[None]
        return F.scaled_dot_product_attention(q[None],extend(keys,k),extend(values,v),
                                              attn_mask=bias.to(q.dtype),scale=1.)
    return F.scaled_dot_product_attention(q[None],keys[None,None].expand(1,len(q),-1,-1),
             values[None,None].expand(1,len(q),-1,-1),attn_mask=mask.to(q.dtype),scale=1.)

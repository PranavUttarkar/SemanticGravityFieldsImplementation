"""One KV head. Keys enter before RoPE. No retained computation graphs."""
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Config:
    anchor: int = 47
    span: int = 1024
    window: int = 384
    bridge: int = 128
    wells: int = 384
    recall: int = 128
    mass_bias: float = 0.5
    protection: float = 0.02
    replay_bias: float = 0.
    matched_bridge: bool = False
    sharpen: bool = False

    def __post_init__(self):
        if min(self.anchor, self.recall, self.wells) < 0 or min(self.window, self.bridge) < 1:
            raise ValueError('Invalid budget')
        if self.window + self.bridge * 2 + self.recall >= self.span:
            raise ValueError('Leave frame space for gist and a prefill block')


def frame(p, length, anchor, end, recent):
    if not p.numel() or length <= end:
        return p
    near = end - recent - 1
    age = (length - p - recent).clamp_min(0)
    provisional = near - age / age.max().clamp_min(1) * (near - anchor)
    x, order = provisional.sort()
    gap = min(1., (near - anchor) / max(1, len(x) - 1))
    offset = torch.arange(len(x), device=x.device) * gap
    adjusted = (x - offset).clamp(anchor, near - (len(x)-1)*gap).cummax(0).values
    return torch.empty_like(x).scatter_(0, order, adjusted + offset)


def rotate(x, pos, freq):
    phase = pos.float()[:, None] * freq
    a, b = x.float().chunk(2, -1)
    c, s = phase.cos(), phase.sin()
    return torch.cat((a*c-b*s, b*c+a*s), -1).to(x.dtype)


class Field:
    def __init__(self, config, sample, mode='field'):
        self.cfg, self.mode, self.length = config, mode, 0
        self.exact = self.gist = self.pool = sample.new_empty((0, 2, sample.size(-1)))
        self.pos = self.mass = self.usage = sample.new_empty(0, dtype=torch.float32)
        self.keep = sample.new_empty(0, dtype=torch.bool)

    def nbytes(self):
        return sum(t.untyped_storage().nbytes() for t in
                   (self.exact, self.gist, self.pool, self.pos, self.mass, self.usage, self.keep))

    def absorb(self, kv, p):
        self.gist = torch.cat((self.gist, kv))
        self.pos = torch.cat((self.pos, p.float()))
        self.mass = torch.cat((self.mass, torch.ones_like(p).float()))
        self.usage = torch.cat((self.usage, torch.zeros_like(p).float()))
        while len(self.mass) > self.cfg.wells:
            self.merge()

    def merge(self):
        # Greedy disjoint pairs, recomputing costs after each parallel round.
        n = len(self.mass)
        k = F.normalize(self.gist[:, 0].float())
        penalty = self.cfg.protection * (self.mass.log() + 10*self.usage)
        cost = 1 - k @ k.T + penalty[:, None] + penalty
        if self.cfg.sharpen:
            # Preserve pairs whose keys look similar but values disagree.
            v = F.normalize(self.gist[:, 1].float())
            cost += .25 * (1 - v @ v.T)
        cost.fill_diagonal_(torch.inf)
        best, partner = cost.min(1)
        used, pairs = set(), []
        order = best.argsort()
        for i, j in zip(order.tolist(), partner[order].tolist()):
            if i not in used and j not in used:
                pairs.append((i, j))
                used.update((i, j))
                if len(pairs) == n - self.cfg.wells:
                    break
        a, b = torch.tensor(pairs, device=k.device).T
        total = self.mass[a] + self.mass[b]
        w = self.mass[b] / total
        merged = torch.lerp(self.gist[a].float(), self.gist[b].float(), w[:, None, None])
        if self.cfg.sharpen:
            # Use the sharper representative only for strongly diluted old
            # wells. Keep aggregate age and true mass for the position frame.
            young = torch.where(self.pos[a]>self.pos[b],a,b)
            old = torch.where(young==a,b,a)
            restore = (self.mass[old]>=4*self.mass[young]) & (
                self.gist[old,0].float().norm(dim=1)<.75*self.gist[young,0].float().norm(dim=1))
            merged = torch.where(restore[:,None,None],self.gist[young].float(),merged)
        self.gist[a] = merged.to(self.gist)
        self.pos[a] = torch.lerp(self.pos[a], self.pos[b], w)
        self.usage[a] += self.usage[b]
        self.mass[a] = total
        live = torch.ones(n, device=k.device, dtype=torch.bool)
        live[b] = False
        self.gist, self.pos, self.mass, self.usage = (
            t[live] for t in (self.gist, self.pos, self.mass, self.usage))

    def read(self, kv, keep, queries=None, freq=None):
        c, L, size = self.cfg, self.length, len(kv)
        device = kv.device
        a = min(c.anchor, L)
        local = self.mode == 'local'
        full = self.mode == 'full'
        if local:
            a = 0
        r = len(self.exact) - a
        q0 = L if full else min(L, c.anchor + c.span - size + 1)
        query = torch.arange(q0, q0 + size, device=device)
        g = frame(self.pos, L, a, q0, r + len(self.pool))
        p = torch.cat((torch.arange(a, device=device), g,
                       torch.arange(q0-r-len(self.pool), q0+size, device=device)))
        data = torch.cat((self.exact[:a], self.gist, self.pool, self.exact[a:], kv))
        bias = torch.zeros(size, len(data), device=device)
        bias[:, a:a+len(g)] = c.mass_bias * self.mass.log()
        if c.sharpen:
            bias[:, a:a+len(g)].clamp_max_(math.log(32))
        bias[:, a+len(g):a+len(g)+len(self.pool)] = c.replay_bias
        delta = query[:, None] - p
        bias.masked_fill_(delta < 0, -torch.inf)
        if local:
            bias.masked_fill_(delta >= 512, -torch.inf)
        if len(g) and queries is not None and c.protection:
            # Sample the final query from each block before changing well IDs.
            keys = rotate(data[:, 0], p, freq)
            q = rotate(queries[:, -1:], query[-1:], freq)[:, 0]
            prob = (q.float() @ keys.float().T + bias[-1]).softmax(-1)
            self.usage = 0.9*self.usage + 0.1*prob[:, a:a+len(g)].mean(0)
        self.length += size
        self.exact = torch.cat((self.exact, kv))
        self.keep = torch.cat((self.keep, keep))
        if full:
            return data, p, query, bias
        if local:
            self.exact = self.exact[-511:].clone()
            self.keep = self.keep[-511:].clone()
        else:
            overflow = len(self.exact) - c.anchor - c.window
            if overflow >= c.bridge or (overflow > 0 and not c.wells and not c.matched_bridge):
                end = a + overflow
                if c.wells:
                    mask = self.keep[a:end]
                    true_p = torch.arange(self.length - len(self.exact) + a,
                                          self.length - len(self.exact) + end, device=device)
                    self.absorb(self.exact[a:end][mask], true_p[mask])
                self.exact = torch.cat((self.exact[:a], self.exact[end:]))
                self.keep = torch.cat((self.keep[:a], self.keep[end:]))
        return data, p, query, bias

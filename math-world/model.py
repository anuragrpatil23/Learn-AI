"""A transformer that reads left to right, for learn-ai experiment 3.

Pre-norm blocks (LayerNorm), rotary positions, GELU computation step of 4 x width,
tied input and output tables. Several questions are packed into one window; each
piece looks back only at pieces of its own question (doc_ids), so packing never lets
one question see another, and a test question given alone is seen the same way.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask
    HAVE_FLEX = True
except Exception:  # older torch
    HAVE_FLEX = False

PLAIN_ATTENTION = False

# The ladder (proposed, for Anurag's review). Parameters counted with params() below.
SIZES = {
    "1m":   dict(n_layer=5,  d=128,  n_head=4),
    "10m":  dict(n_layer=8,  d=320,  n_head=5),
    "30m":  dict(n_layer=10, d=512,  n_head=8),
    "300m": dict(n_layer=24, d=1024, n_head=16),
    "3b":   dict(n_layer=38, d=2560, n_head=20),
}


@dataclass
class Config:
    vocab: int
    n_layer: int
    d: int
    n_head: int
    window: int = 512


def rotary(T, hd, device, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=device).float() / hd))
    t = torch.arange(T, device=device).float()
    f = torch.outer(t, inv)
    return f.cos(), f.sin()


def apply_rotary(x, cos, sin):
    # x: B, H, T, hd
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[None, None], sin[None, None]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.stack((y1, y2), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h, self.hd = c.n_head, c.d // c.n_head
        self.qkv = nn.Linear(c.d, 3 * c.d, bias=False)
        self.out = nn.Linear(c.d, c.d, bias=False)

    def forward(self, x, cos, sin, mask, cache=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        if cache is not None:  # generation: append to the cache, attend to everything in it
            # room is set aside once, with 40 places to spare: growing by one piece at a time left the GPU's memory
            # full of cast-off copies (76.8 GB at 300M)
            n = cache.get("n", 0)
            if n == 0 or n + T > cache["k"].shape[2]:
                for name, t in (("k", k), ("v", v)):
                    room = t.new_empty(B, self.h, n + T + 40, self.hd)
                    if n:
                        room[:, :, :n] = cache[name][:, :, :n]
                    cache[name] = room
            cache["k"][:, :, n:n + T], cache["v"][:, :, n:n + T] = k, v
            cache["n"] = n + T
            upto = max(n + T, cache.get("upto", 0))  # more than is written, if the mask hides the rest (rl/sample.py)
            k, v = cache["k"][:, :, :upto], cache["v"][:, :, :upto]
            # mask (optional): prompts of unequal length padded on the left (rl/sample.py)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                               is_causal=(mask is None and T > 1 and k.shape[2] == T))
        elif HAVE_FLEX and mask is not None and not isinstance(mask, torch.Tensor):
            y = flex_attention(q, k, v, block_mask=mask)
        elif PLAIN_ATTENTION:  # written out, so forward-mode slopes work (snapshots only)
            att = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)
            m = mask if mask is not None else torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            att = att.masked_fill(~m, float("-inf")).softmax(-1)
            y = att @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(c.d), nn.LayerNorm(c.d)
        self.attn = Attention(c)
        self.up = nn.Linear(c.d, 4 * c.d, bias=False)
        self.down = nn.Linear(4 * c.d, c.d, bias=False)

    def forward(self, x, cos, sin, mask, cache=None):
        x = x + self.attn(self.n1(x), cos, sin, mask, cache)
        return x + self.down(F.gelu(self.up(self.n2(x))))


class GPT(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.embed = nn.Embedding(c.vocab, c.d)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.norm = nn.LayerNorm(c.d)
        self.apply(self._init)
        for b in self.blocks:  # scale residual outputs, as GPT-2
            for p in (b.attn.out.weight, b.down.weight):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * c.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def params(self):
        total = sum(p.numel() for p in self.parameters())
        return {"total": total, "without_table": total - self.embed.weight.numel()}

    def forward(self, idx, mask=None, cache=None, start=0):
        """Rotary positions depend only on the distance between two pieces, so with the
        question mask a question scores the same wherever it sits in a window."""
        T = idx.shape[1]
        cos, sin = rotary(start + T, self.c.d // self.c.n_head, idx.device)
        cos, sin = cos[start:], sin[start:]
        x = self.embed(idx)
        for i, b in enumerate(self.blocks):
            x = b(x, cos, sin, mask, None if cache is None else cache[i])
        return self.norm(x) @ self.embed.weight.T  # scores for every piece of the menu


def doc_mask(doc_ids, use_flex):
    """Each piece sees earlier pieces of the same question only. doc_ids: B, T (int)."""
    B, T = doc_ids.shape
    if use_flex and HAVE_FLEX:
        def fn(b, h, q, kv):
            return (doc_ids[b, q] == doc_ids[b, kv]) & (q >= kv)
        return create_block_mask(fn, B, None, T, T, device=doc_ids.device)
    causal = torch.ones(T, T, dtype=torch.bool, device=doc_ids.device).tril()
    same = doc_ids[:, :, None] == doc_ids[:, None, :]
    return (same & causal)[:, None]

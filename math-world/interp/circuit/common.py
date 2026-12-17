"""Shared pieces for the 4+3 circuit work (experiment 5): the model, the sums, and a forward
pass written out so that any head's or neuron's output can be read or replaced."""
import math, pathlib, sys
import torch
import torch.nn.functional as F
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import menu as Me
from evaluate import load
from model import rotary, apply_rotary

OUT = ROOT / "interp" / "out" / "circuit"
PIECES, INDEX, WORDS = Me.load(ROOT / "menu.json")
END, SEP = INDEX["<end>"], INDEX["<sep>"]
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def get_model(size="30m"):
    net, _ = load(ROOT / "data" / "runs" / f"maths-{size}" / "final.pt", DEV)
    return net.float().eval()


def ids(q):
    return [INDEX[p] for p in Me.cut(q, "", WORDS)] + [SEP]


@torch.no_grad()
def greedy(net, qs, stop=24, bs=1024):
    """Greedy answers, batching questions of equal length."""
    out, by = [None] * len(qs), {}
    for i, q in enumerate(qs):
        by.setdefault(len(ids(q)), []).append(i)
    for group in by.values():
        for s in range(0, len(group), bs):
            g = group[s:s + bs]
            seq = torch.tensor([ids(qs[i]) for i in g], device=DEV)
            n = seq.shape[1]
            for _ in range(stop):
                nxt = net(seq)[:, -1].argmax(-1, keepdim=True)
                seq = torch.cat([seq, nxt], 1)
                if (seq[:, n:] == END).any(1).all():
                    break
            for i, row in zip(g, seq[:, n:].tolist()):
                row = row[:row.index(END)] if END in row else row
                out[i] = "".join(PIECES[t] for t in row)
    return out


@torch.no_grad()
def run(net, seq, patch=None, keep=False, places=None, block=()):
    """The model's forward pass written out. Returns scores and, with keep, every activation:
    resid[l] (before layer l; the last is the end), z[l] (B,T,H,hd: each head's output before the
    out matrix), att[l] (B,H,T,T), mlp[l] (B,T,d), neu[l] (B,T,4d).
    patch(kind, layer, value) may return a changed value, for kind in resid, att, z, attn_out, neu, mlp.
    places: a place number per piece (default 0, 1, 2, ...), to open or close gaps without adding pieces.
    block: (asking position, looked-at position) pairs no head may use."""
    patch = patch or (lambda k, l, v: v)
    B, T = seq.shape
    H, hd = net.c.n_head, net.c.d // net.c.n_head
    cos, sin = rotary(T, hd, seq.device)
    if places is not None:
        inv = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, device=seq.device).float() / hd))
        f = torch.outer(torch.tensor(places, device=seq.device).float(), inv)
        cos, sin = f.cos(), f.sin()
    causal = torch.ones(T, T, dtype=torch.bool, device=seq.device).tril()
    for a_, b_ in block: causal[a_, b_] = False
    c = {k: [] for k in ("resid", "z", "att", "mlp", "neu", "attn_out")}
    x = net.embed(seq)
    for l, b in enumerate(net.blocks):
        x = patch("resid", l, x)
        if keep: c["resid"].append(x)
        q, k, v = b.attn.qkv(b.n1(x)).view(B, T, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        att = ((q @ k.transpose(-2, -1)) / math.sqrt(hd)).masked_fill(~causal, float("-inf")).softmax(-1)
        att = patch("att", l, att)
        z = patch("z", l, (att @ v).transpose(1, 2))
        ao = patch("attn_out", l, b.attn.out(z.reshape(B, T, -1)))
        x = x + ao
        neu = patch("neu", l, F.gelu(b.up(b.n2(x))))
        m = patch("mlp", l, b.down(neu))
        x = x + m
        if keep:
            for n, t in (("att", att), ("z", z), ("mlp", m), ("neu", neu), ("attn_out", ao)): c[n].append(t)
    x = patch("resid", len(net.blocks), x)
    if keep: c["resid"].append(x)
    return net.norm(x) @ net.embed.weight.T, c

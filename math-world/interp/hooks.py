"""Run a question through the maths model and get back everything inside it (learn-ai experiment 5).

  from hooks import Lens                      # run from math-world/ with: .venv-chat/bin/python interp/x.py
  L = Lens()                                  # the 30M model, on the Apple GPU if there is one
  t = L.run("What is 4+3?")                   # <sep> is added; pass answer="7" to add answer pieces after it
  t.pieces                                    # ['What', ' ', 'is', ' ', '4', '+', '3', '?', '<sep>']
  t.pattern[layer]    B, head, to, from       # attention after softmax: how much `to` looks at `from`
  t.z[layer]          B, T, head, 64          # each head's output before the block's out matrix
  t.head_out(layer)   B, T, head, 512         # the same, as what each head adds to the residual stream
  t.mlp[layer]        B, T, 2048              # every neuron, after GELU
  t.pre               B, T, 512               # residual stream before block 0 (the input rows)
  t.mid[layer]        B, T, 512               # after the block's attention, before its MLP
  t.resid[layer]      B, T, 512               # after the block
  t.logits            B, T, 354               # scores for the next piece, read at each position
  L.generate("What is 4+3?")                  # greedy answer, as chat.py

Several at once: L.run_ids([[ids], [ids]]). Rows are padded on the right with <pad>; the model only looks left,
so the padding changes nothing. t.length gives each row's real length.

To change something on the way through (patching, ablation), pass edit(site, layer, x) -> x. It is called at
  ("pre", 0), then for each layer ("pattern", l), ("z", l), ("mid", l), ("mlp", l), ("resid", l)
with the tensors shaped as above, and whatever it returns is used (None means leave it alone). Do not edit in place
if you still need the original. Layers, heads and neurons count from 0 everywhere. No gradients unless grad=True.
"""
import json, math, pathlib, sys
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import menu as Me   # noqa: E402
import model as Mo  # noqa: E402

PAD, END, SEP = 0, 1, 2


@dataclass
class Trace:
    ids: torch.Tensor
    length: list
    out_weight: list
    piece_names: list
    pre: torch.Tensor = None
    logits: torch.Tensor = None
    pattern: list = field(default_factory=list)
    z: list = field(default_factory=list)
    mid: list = field(default_factory=list)
    mlp: list = field(default_factory=list)
    resid: list = field(default_factory=list)

    @property
    def pieces(self):  # the first row's
        return self.row(0)

    def row(self, b):
        return [self.piece_names[i] for i in self.ids[b, :self.length[b]].tolist()]

    def head_out(self, layer):
        z = self.z[layer]
        B, T, H, hd = z.shape
        w = self.out_weight[layer].view(-1, H, hd)  # 512, head, 64
        return torch.einsum("bthk,dhk->bthd", z, w)


class Lens:
    def __init__(self, size="30m", dev=None, path=None):
        self.dev = dev or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        path = path or ROOT / "data" / "runs" / f"maths-{size}" / "final.pt"
        s = torch.load(path, map_location=self.dev, weights_only=False)
        self.net = Mo.GPT(Mo.Config(**s["config"])).to(self.dev).float().eval()
        self.net.load_state_dict(s["model"])
        self.net.requires_grad_(False)
        self.c = self.net.c
        self.pieces, self.index, self.words = Me.load(ROOT / "menu.json")

    def encode(self, text, kind="", answer=None, sep=True):
        ids = [self.index[p] for p in Me.cut(text, kind, self.words)]
        if sep:
            ids.append(SEP)
        if answer:
            ids += [self.index[p] for p in Me.cut(answer, kind, self.words)]
        return ids

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids)

    def run(self, question, kind="", answer=None, edit=None, keep=None, grad=False):
        qs = [question] if isinstance(question, str) else question
        ans = answer if isinstance(answer, (list, tuple)) else [answer] * len(qs)
        return self.run_ids([self.encode(q, kind, a) for q, a in zip(qs, ans)], edit, keep, grad)

    def run_ids(self, rows, edit=None, keep=None, grad=False):
        """keep: only these of pattern, z, mid, mlp, resid are returned (all by default), to save memory."""
        rows = [list(map(int, r)) for r in rows]
        n = max(map(len, rows))
        ids = torch.tensor([r + [PAD] * (n - len(r)) for r in rows], device=self.dev)
        with torch.set_grad_enabled(grad):
            return self._forward(ids, [len(r) for r in rows], edit, keep)

    def _forward(self, ids, length, edit, keep):
        net, c = self.net, self.c
        B, T = ids.shape
        H, hd = c.n_head, c.d // c.n_head
        t = Trace(ids, length, [b.attn.out.weight for b in net.blocks], self.pieces)

        def site(name, layer, x):
            if edit is not None:
                y = edit(name, layer, x)
                x = x if y is None else y
            if name == "pre":
                t.pre = x
            elif keep is None or name in keep:
                getattr(t, name).append(x)
            return x

        cos, sin = Mo.rotary(T, hd, ids.device)
        causal = torch.ones(T, T, dtype=torch.bool, device=ids.device).tril()
        x = site("pre", 0, net.embed(ids))
        for i, b in enumerate(net.blocks):
            q, k, v = b.attn.qkv(b.n1(x)).view(B, T, 3, H, hd).permute(2, 0, 3, 1, 4)
            q, k = Mo.apply_rotary(q, cos, sin), Mo.apply_rotary(k, cos, sin)
            att = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
            att = site("pattern", i, att.masked_fill(~causal, float("-inf")).softmax(-1))
            z = site("z", i, (att @ v).transpose(1, 2))
            x = site("mid", i, x + b.attn.out(z.reshape(B, T, c.d)))
            h = site("mlp", i, F.gelu(b.up(b.n2(x))))
            x = site("resid", i, x + b.down(h))
        t.logits = net.norm(x) @ net.embed.weight.T
        return t

    @torch.no_grad()
    def generate(self, question, kind="", edit=None, stop=100):
        """Greedy answer as text. edit, if given, is applied at every step (the sequence grows by one each time)."""
        ids, out = self.encode(question, kind), []
        for _ in range(stop):
            nxt = int(self.run_ids([ids], edit, keep=()).logits[0, -1].argmax())
            if nxt == END:
                break
            out.append(nxt)
            ids.append(nxt)
        return self.decode(out)


if __name__ == "__main__":  # check: same scores as the model's own forward pass
    L = Lens()
    qs = ["What is 4+3?", "What is 4 + 3?", "Solve 2*x + 6 = 0 for x.", "What is 15+3?"]
    t = L.run(qs)
    worst = 0
    for b, q in enumerate(qs):
        ids = torch.tensor([L.encode(q)], device=L.dev)
        with torch.no_grad():
            worst = max(worst, float((L.net(ids)[0] - t.logits[b, :t.length[b]]).abs().max()))
        print(q, "->", L.generate(q))
    total = t.mid[0] - t.pre - t.head_out(0).sum(2)
    print("largest score difference from model.py:", worst, "| heads add up to the attention output within", float(total.abs().max()))
    print({k: tuple(getattr(t, k)[0].shape) for k in ("pattern", "z", "mid", "mlp", "resid")}, "layers", len(t.mlp))

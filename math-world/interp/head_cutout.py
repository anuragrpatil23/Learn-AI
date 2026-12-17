"""How much each head matters: replace its output by its average everywhere and see the answers' loss rise
(learn-ai experiment 5). Writes out/map/head_cutout.json.

  .venv-chat/bin/python interp/head_cutout.py [questions per kind, default 10]

Only the cut layer and the ones after it are run again; what comes before does not change.
"""
import json, sys, time

import numpy as np
import torch
import torch.nn.functional as F

from hooks import Lens, Mo, ROOT, PAD, SEP

PER_KIND = int(sys.argv[1]) if len(sys.argv) > 1 else 10
L = Lens(); net = L.net; H, hd = L.c.n_head, L.c.d // L.c.n_head
d = ROOT / "data/prepared/interpolate"
tok = np.memmap(d / "tokens.bin", dtype=np.uint16, mode="r")
off, kind = np.load(d / "offsets.npy"), np.load(d / "kind.npy")
r = np.random.default_rng(1)
rows = [tok[off[i]:off[i + 1]].astype(int).tolist() for k in range(kind.max() + 1) for i in r.choice(np.where(kind == k)[0], PER_KIND, replace=False)]
rows.sort(key=len)
t0 = time.time()


def attention(b, x, cos, sin):
    """Each head's output before the out matrix: B, T, head, 64."""
    B, T, D = x.shape
    q, k, v = b.attn.qkv(b.n1(x)).view(B, T, 3, H, hd).permute(2, 0, 3, 1, 4)
    q, k = Mo.apply_rotary(q, cos, sin), Mo.apply_rotary(k, cos, sin)
    return F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2)


def finish(x, z, l, cos, sin):
    b = net.blocks[l]
    x = x + b.attn.out(z.flatten(2))
    x = x + b.down(F.gelu(b.up(b.n2(x))))
    for b in net.blocks[l + 1:]:
        x = b(x, cos, sin, None)
    return x


with torch.no_grad():
    batches = []
    zsum = torch.zeros(L.c.n_layer, H, hd, device=L.dev); npos = 0
    for s in range(0, len(rows), 70):
        rs = rows[s:s + 70]; T = max(map(len, rs))
        ids = torch.tensor([q + [PAD] * (T - len(q)) for q in rs], device=L.dev)
        cos, sin = Mo.rotary(T, hd, L.dev)
        at = torch.arange(T - 1, device=L.dev)[None]
        sp = torch.tensor([q.index(SEP) for q in rs], device=L.dev)[:, None]
        n = torch.tensor([len(q) for q in rs], device=L.dev)[:, None]
        ans = (at >= sp) & (at < n - 1)
        real = (ids != PAD)[:, :, None, None]
        x = net.embed(ids); pre, zs = [], []
        for l, b in enumerate(net.blocks):
            z = attention(b, x, cos, sin); pre.append(x); zs.append(z)
            zsum[l] += (z * real).sum((0, 1))
            x = b(x, cos, sin, None)
        npos += sum(map(len, rs))
        batches.append((ids, ans, cos, sin, pre, zs, x))
    zmean = zsum / npos

    def score(get):
        out = []
        for B in batches:
            ids, ans = B[0], B[1]
            lp = (net.norm(get(B)[:, :-1][ans]) @ net.embed.weight.T).log_softmax(-1)  # answer positions only
            gold = ids[:, 1:][ans]
            ok = torch.ones_like(ans); ok[ans] = lp.argmax(-1) == gold
            out.append(torch.stack([-lp.gather(1, gold[:, None]).sum(), ans.sum().float(), ok.all(1).sum().float()]))
        x = torch.stack(out).sum(0).tolist()
        return x[0] / x[1], x[2] / len(rows)

    base = score(lambda B: B[6])
    res = []
    for l in range(L.c.n_layer):
        for h in range(H):
            def get(B):
                z = B[5][l].clone(); z[:, :, h] = zmean[l, h]
                return finish(B[4][l], z, l, B[2], B[3])
            loss, acc = score(get)
            res.append(dict(layer=l, head=h, loss_rise_without=round(loss - base[0], 4), right_drop_without=round(base[1] - acc, 4)))
        print("layer", l, f"{time.time() - t0:.0f}s", flush=True)
(ROOT / "interp/out/map/head_cutout.json").write_text(json.dumps(dict(questions=len(rows), answer_loss=base[0], answers_right=base[1], heads=res), indent=1))
print("answers: loss %.4f, right %.4f" % base)

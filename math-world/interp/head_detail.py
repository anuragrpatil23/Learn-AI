"""What each kind of piece looks at, head by head, and what sets each head apart (learn-ai experiment 5).
Rewrites the labels in out/map/heads.json; writes out/map/sums_contrast.json ("4+3" against "4 + 3").

  .venv-chat/bin/python interp/head_detail.py
"""
import collections, json

import numpy as np
import torch

from hooks import Lens, ROOT, PAD, SEP
from mapdata import sample, structure, DIG, OPS

OUT = ROOT / "interp/out/map"
L = Lens(); NL, H = L.c.n_layer, L.c.n_head
Q = sorted(sample(20), key=lambda q: len(q[1]))
FROM = ["first digits", "later digits", "operators", "spaces", "words", "<sep>", "answer pieces"]
TO = ["itself", "earlier digits of its own number", "the piece just before", "first digits of other numbers", "later digits of other numbers",
      "operators", "spaces", "<sep>", "the first piece", "other words", "single letters", "brackets, commas and stops"]
got = torch.zeros(NL, H, len(FROM), len(TO)); n_from = torch.zeros(len(FROM))
words = torch.zeros(NL, H, len(L.pieces))      # attention given to each piece, by identity
seen = torch.zeros(len(L.pieces))
for s in range(0, len(Q), 48):
    rows = [q[1] for q in Q[s:s + 48]]
    t = L.run_ids(rows, keep=("pattern",)); T = t.ids.shape[1]
    fr, to = np.zeros((len(rows), len(FROM), T), np.float32), np.zeros((len(rows), len(TO), T, T), np.float32)
    for r, ids in enumerate(rows):
        p = [L.pieces[i] for i in ids]; n = len(p); f, start, place = structure(p)
        sp = p.index("<sep>"); a = np.arange(n); inq = a < sp
        dig, num = f["a digit"], np.where(f["a digit"], np.cumsum(start), -1)
        is_sp = np.array([x == " " for x in p]); op, wd = f["an operator"], f["a word"]
        for c, m in enumerate([start & inq, dig & ~start & inq, op & inq, is_sp & inq, wd & inq, a == sp, (a > sp) & (a < n - 1)]):
            fr[r, c, :n] = m
        i, j = a[:, None], a[None]; own = (num[:, None] == num[None]) & dig[:, None]
        left = j <= i; done = np.zeros((n, n), bool)
        # each earlier piece falls in the first box that fits, so a row of the table adds to 100%
        for c, m in enumerate([j == i, own & (j < i), j == i - 1, start[None] & ~own, (dig & ~start)[None] & ~own, op[None], is_sp[None],
                               j == sp, j == 0, wd[None], f["a single letter"][None], np.ones((1, n), bool)]):
            m = np.broadcast_to(m, (n, n)) & left & ~done
            to[r, c, :n, :n] = m; done |= m
    fr, to = torch.from_numpy(fr).to(L.dev), torch.from_numpy(to).to(L.dev)
    n_from += fr.sum((0, 2)).cpu()
    real = (t.ids != PAD).float(); flat = t.ids.flatten()
    seen.index_add_(0, flat.cpu(), real.flatten().cpu())
    for l in range(NL):
        got[l] += torch.einsum("bhij,bcij,bqi->hqc", t.pattern[l], to, fr).cpu()
        rec = (t.pattern[l] * real[:, None, :, None]).sum(2)
        for h in range(H):
            words[l, h].index_add_(0, flat.cpu(), rec[:, h].flatten().cpu())
share = (got / n_from[None, None, :, None]).numpy()      # layer, head, from, to
mean = share.mean((0, 1))
heads = json.loads((OUT / "heads.json").read_text())
for x in heads:
    l, h = x["layer"], x["head"]
    s = share[l, h]; ex = s - mean
    cells = sorted(((ex[i, j], i, j) for i in range(len(FROM)) for j in range(len(TO))), reverse=True)
    pick = []
    for e, i, j in cells:
        if e < 0.15 or len(pick) == 2: break
        if all(j != b for _, b in pick): pick.append((i, j))
    say = [f"{FROM[i]} look at {TO[j]} ({s[i, j]:.0%}, average head {mean[i, j]:.0%})" for i, j in pick]
    tot = words[l, h].sum()
    fav = torch.topk(words[l, h] / tot, 4)
    x["label"] = "; ".join(say) if say else "spread out, like the average head"
    x["table"] = {FROM[i]: {TO[j]: round(float(s[i, j]), 3) for j in range(len(TO))} for i in range(len(FROM))}
    x["most_looked_at"] = [[L.pieces[int(i)], round(float(v), 3)] for v, i in zip(*fav)]
    print(l, h, x["label"], "| top pieces", x["most_looked_at"], "| cut", x.get("loss_rise_without"))
(OUT / "heads.json").write_text(json.dumps(heads, indent=1))
(OUT / "heads_average.json").write_text(json.dumps({FROM[i]: {TO[j]: round(float(mean[i, j]), 3) for j in range(len(TO))} for i in range(len(FROM))}, indent=1))
print("average head:"); print(np.round(mean, 2))

# ---- sums: one-digit first number touching the sign (fails) against two that work
def batch(fmt, firsts):
    qs = [(a, b) for a in firsts for b in range(1, 10)]
    rows = [L.encode(fmt.format(a=a, b=b)) for a, b in qs]
    t = L.run_ids(rows); p = t.pieces
    op = next(i for i, x in enumerate(p) if x == "+")
    right = []
    nxt = t.logits[:, -1].argmax(-1).tolist()
    for (a, b), g in zip(qs, nxt): right.append(L.pieces[g] == str(a + b)[0])
    return t, dict(op=op, b=len(p) - 3, a=op - (2 if p[op - 1] == " " else 1), sep=len(p) - 1), float(np.mean(right))
sets = {"4+3": batch("What is {a}+{b}?", range(2, 10)), "4 + 3": batch("What is {a} + {b}?", range(2, 10)),
        "15+3": batch("What is {a}+{b}?", range(12, 20))}
out = {"first_answer_piece_right": {k: round(v[2], 3) for k, v in sets.items()}}
print(out)
look = []
for l in range(NL):
    for h in range(H):
        r = dict(layer=l, head=h)
        for k, (t, w, _) in sets.items():
            P = t.pattern[l][:, h].mean(0)
            for x, y in (("op", "a"), ("b", "a"), ("b", "op"), ("sep", "a"), ("sep", "b"), ("sep", "op")):
                r[f"{k}: {x} to {y}"] = round(float(P[w[x], w[y]]), 3)
        look.append(r)
out["heads"] = look
for x, y in (("op", "a"), ("b", "a"), ("sep", "a"), ("sep", "op")):
    c = f"{x} to {y}"
    top = sorted(look, key=lambda r: -abs(r[f"4+3: {c}"] - r[f"4 + 3: {c}"]))[:6]
    print(c, [(r["layer"], r["head"], *(r[f"{k}: {c}"] for k in sets)) for r in top])
N = json.loads((OUT / "neuron_labels.json").read_text())["labels"]
neu = []
for where in ("op", "b", "sep"):
    for l in range(NL):
        m = {k: t.mlp[l][:, w[where]] for k, (t, w, _) in sets.items()}
        f, g, e = (m[k].mean(0) for k in ("4+3", "4 + 3", "15+3"))
        sd = torch.cat([m[k] - m[k].mean(0) for k in m]).std(0) + 0.1
        # the failing sums stand apart from both that work, on the same side
        d1, d2 = f - g, f - e
        gap = torch.where(d1.sign() == d2.sign(), torch.minimum(d1.abs(), d2.abs()), torch.zeros_like(d1))
        for i in gap.topk(5).indices.tolist():
            neu.append(dict(at=where, layer=l, index=i, gap=round(float(gap[i]), 2), gap_in_spreads=round(float(gap[i] / sd[i]), 1),
                            fails=round(float(f[i]), 2), spaced=round(float(g[i]), 2), two_digit=round(float(e[i]), 2), label=N[l][i]))
out["neurons"] = neu
(OUT / "sums_contrast.json").write_text(json.dumps(out, indent=1))
for where in ("op", "b", "sep"):
    print("at", where)
    for x in sorted((x for x in neu if x["at"] == where), key=lambda x: -x["gap"])[:8]: print("  ", x)

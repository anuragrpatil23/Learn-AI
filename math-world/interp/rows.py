"""Where the 354 input and output rows sit (learn-ai experiment 5). The model uses one table for both.

  .venv-chat/bin/python interp/rows.py      # writes out/map/rows.json, rows_pca.png, digits.png, digits_shapes.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hooks import Lens, ROOT

OUT = ROOT / "interp/out/map"
L = Lens(dev="cpu")
W = L.net.embed.weight.numpy().astype(np.float64)
P = L.pieces
OPS = "+-*/=<>"
group = {p: ("digit" if p.isdigit() else "mark" if p[0] == "<" and len(p) > 1 else "operator" if p in OPS else "space" if p == " "
             else "word" if len(p) > 1 else "letter" if p.isalpha() else "symbol") for p in P}
INK, SOFT = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.edgecolor": "#cccccc", "axes.spines.top": False, "axes.spines.right": False})

# nearest rows, by angle (cosine)
U = W / np.linalg.norm(W, axis=1, keepdims=True)
cos = U @ U.T
np.fill_diagonal(cos, -2)
near = {p: [(P[j], round(float(cos[i, j]), 3)) for j in np.argsort(-cos[i])[:8]] for i, p in enumerate(P)}

# all rows, two main directions
X = W - W.mean(0)
_, S, Vt = np.linalg.svd(X, full_matrices=False)
xy = X @ Vt[:2].T
var = S ** 2 / (S ** 2).sum()
# how many directions hold 90% of the spread
dims90 = int((var.cumsum() < 0.9).sum() + 1)

KINDS = (("words, marks and other symbols", ("word", "mark", "symbol"), "#bbbbbb", 1, 14), ("digits", ("digit",), "#257de0", 3, 42),
         ("operators and the space", ("operator", "space"), "#f47230", 3, 42), ("single letters", ("letter",), "#00b894", 2, 30))
fig, axs = plt.subplots(1, 2, figsize=(14, 6.5), dpi=150)
top = np.array([xy[k] for k, p in enumerate(P) if group[p] == "digit" or p in "+-*/ "])
lo, hi = top.min(0) - [0.5, 0.3], top.max(0) + [0.5, 0.3]
for ax, zoom in zip(axs, (False, True)):
    for name, gs, col, z, size in KINDS:
        i = [k for k, p in enumerate(P) if group[p] in gs]
        ax.scatter(xy[i, 0], xy[i, 1], s=size, c=col, zorder=z, label=name, edgecolors="white", linewidths=0.8)
    ax.set_xlabel(f"direction 1 ({var[0]:.0%} of the spread)"); ax.set_ylabel(f"direction 2 ({var[1]:.0%})")
    if zoom:
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_title("The corner with the digits, close up", loc="left", fontsize=12)
        for k, p in enumerate(P):
            if group[p] != "word" and (xy[k] > lo).all() and (xy[k] < hi).all():
                ax.annotate("space" if p == " " else p, xy[k], xytext=(5, 4), textcoords="offset points", fontsize=9, zorder=4)
    else:
        ax.set_title("The 354 rows of the 30M model's table, two widest directions", loc="left", fontsize=12)
        ax.legend(frameon=False, loc="best")
        ends = set(np.argsort(xy[:, 0])[-6:]) | set(np.argsort(xy[:, 1])[:4])
        for k in ends:
            ax.annotate(P[k], xy[k], xytext=(5, 4), textcoords="offset points", fontsize=8, color=SOFT)
fig.tight_layout(); fig.savefig(OUT / "rows_pca.png"); plt.close(fig)

# digits: line or circle?
D = W[[L.index[str(d)] for d in range(10)]]
D = D - D.mean(0)
total = (D ** 2).sum()
d = np.arange(10)


def shape_share(cols):
    """Share of the digits' spread explained by the patterns in cols (functions of the digit), after removing the mean."""
    A = np.stack([c - c.mean() for c in cols], 1).astype(float)
    Q, R = np.linalg.qr(A)
    return float(((Q.T @ D) ** 2).sum() / total), A.shape[1]


wave = lambda k: ([np.cos(2 * np.pi * k * d / 10), np.sin(2 * np.pi * k * d / 10)] if k < 5 else [(-1.0) ** d])
tests = {"a line (size of the digit)": [d], "odd or even": wave(5), "a circle of 10": wave(1), "a circle of 5": wave(2),
         "a circle of 10/3": wave(3), "a circle of 2.5": wave(4), "0 set apart": [(d == 0) * 1.0], "a line and 0 set apart": [d, (d == 0) * 1.0]}
rng = np.random.default_rng(0)
shapes = {}
for name, c in tests.items():
    s, k = shape_share(c)
    null = []
    for _ in range(2000):  # the same test with the digits' names shuffled
        pm = rng.permutation(10)
        Q, _ = np.linalg.qr(np.stack([(x - x.mean())[pm] for x in map(np.asarray, c)], 1).astype(float))
        null.append(((Q.T @ D) ** 2).sum() / total)
    shapes[name] = dict(share=round(s, 3), directions=k, by_chance=round(k / 9, 3), shuffles_as_good=round(float((np.array(null) >= s - 1e-12).mean()), 4))
_, Sd, Vd = np.linalg.svd(D, full_matrices=False)
pd_ = D @ Vd[:4].T
vd = Sd ** 2 / (Sd ** 2).sum()
Cd = (D @ D.T) / np.outer(np.linalg.norm(D, axis=1), np.linalg.norm(D, axis=1))

fig, axs = plt.subplots(1, 2, figsize=(11, 5), dpi=150)
for ax, (a, b) in zip(axs, ((0, 1), (2, 3))):
    ax.plot(pd_[:, a], pd_[:, b], color="#cccccc", lw=1, zorder=1)
    ax.scatter(pd_[:, a], pd_[:, b], s=60, c="#257de0", zorder=2, edgecolors="white")
    for k in range(10):
        ax.annotate(str(k), (pd_[k, a], pd_[k, b]), xytext=(6, 5), textcoords="offset points", fontsize=12)
    ax.set_xlabel(f"digit direction {a + 1} ({vd[a]:.0%} of the digits' spread)"); ax.set_ylabel(f"digit direction {b + 1} ({vd[b]:.0%})")
    ax.margins(0.12)
fig.suptitle("The ten digit rows on their own (grey line joins 0, 1, 2 ... 9)", x=0.01, ha="left", fontsize=12)
fig.tight_layout(); fig.savefig(OUT / "digits.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
ns = list(tests)[::-1]
ax.barh(ns, [shapes[n]["share"] for n in ns], color="#257de0", height=0.55)
for i, n in enumerate(ns):
    ax.plot([shapes[n]["by_chance"]] * 2, [i - .36, i + .36], color=INK, lw=2)
    ax.text(max(shapes[n]["share"], shapes[n]["by_chance"]) + .008, i, f"{shapes[n]['share']:.0%}", va="center", fontsize=9)
ax.set_xlabel("share of the digits' spread explained (black tick: what chance gives)")
ax.set_title("Which shape do the digit rows make?", loc="left", fontsize=12)
ax.tick_params(left=False); ax.spines["left"].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "digits_shapes.png"); plt.close(fig)

(OUT / "rows.json").write_text(json.dumps(dict(
    rows=[dict(id=i, piece=p, group=group[p], length=round(float(np.linalg.norm(W[i])), 3), xy=[round(float(v), 4) for v in xy[i]], nearest=near[p]) for i, p in enumerate(P)],
    spread_by_direction=[round(float(v), 4) for v in var[:20]], directions_for_90_percent=dims90,
    digit_shapes=shapes, digit_spread=[round(float(v), 4) for v in vd], digit_cosines=np.round(Cd, 3).tolist()), indent=1))
print("directions for 90%:", dims90, "top:", np.round(var[:5], 3))
for n, v in shapes.items(): print(n, v)
print("digit cosines (centred)\n", np.round(Cd, 2))
print("far right:", [(P[k], group[P[k]]) for k in np.argsort(-xy[:, 0])[:12]], "bottom:", [P[k] for k in np.argsort(xy[:, 1])[:12]])
for p in ["<pad>", "0", "1", "5", "9", " ", "+", "-", "*", "/", "x", "a", "<sep>", "<end>", "two", "seven", "Solve", "prime", "What", "remainder", "thousands", "."]:
    if p in near: print(repr(p), near[p][:5])
for g in sorted(set(group.values())): print(g, "mean row length", round(float(np.mean([np.linalg.norm(W[i]) for i, p in enumerate(P) if group[p] == g])), 2))

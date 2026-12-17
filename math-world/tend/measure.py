"""What the tender sees while the model trains (learn-ai experiment 8). All of it comes from training text held out of
practice (mix.py), from pools, and from sums of the spacing probe; none of it from a test set.

quick()  per kind, per difficulty and per pool: accuracy and loss on the same held-out questions every time;
         spacing: one sum written four ways
full()   replies.json, what the model wrote to 12 held-out questions a kind, right or wrong; map.json, for all 80 heads
         where they look, and for 40 neurons a layer, the same ones every time, the 8 pieces where each fires highest
"""
import json, pathlib, sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "interp")); sys.path.insert(0, str(ROOT / "tend"))
import evaluate as Ev  # noqa: E402
import menu as Me      # noqa: E402

PIECES, INDEX, WORDS = Me.load(ROOT / "menu.json")
from mix import PER_KIND, Row    # noqa: E402

END, SEP = 1, 2
NEURONS, REPLIES, MAP = 40, 12, 8


class Few:
    """A handful of questions in the shape pack and greedy want."""
    def __init__(self, rows, kinds, names):
        self.rows = [np.array(r, np.int64) for r, _ in rows]
        self.sep = np.array([s for _, s in rows])
        self.offsets = np.concatenate([[0], np.cumsum([len(r) for r in self.rows])])
        self.kind, self.kinds, self.n = np.array(kinds), names, len(rows)
        self.area_of_kind = np.zeros(len(names), int)

    def question(self, i):
        return self.rows[i]


def spacing_rows():
    """300 sums with one- and two-digit first numbers, each in four spellings."""
    r, rows, kinds, names = np.random.default_rng(8), [], [], []
    for first in (1, 2):
        lo, hi = (1, 10) if first == 1 else (10, 100)
        for op in "+-":
            pairs = [(int(r.integers(lo, hi)), int(r.integers(1, 10))) for _ in range(75)]
            for left, right in ((" ", " "), (" ", ""), ("", " "), ("", "")):
                names.append(f"{first} digit{'s' if first > 1 else ''}, a{left}{op}{right}b")
                for a, b in pairs:
                    q = [INDEX[p] for p in Me.cut(f"What is {a}{left}{op}{right}{b}?", "", WORDS)]
                    ans = [INDEX[p] for p in Me.cut(str(a + b if op == "+" else a - b), "", WORDS)]
                    rows.append((q + [SEP] + ans + [END], len(q))); kinds.append(len(names) - 1)
    return Few(rows, kinds, names)


def text(ids):
    return "".join(PIECES[i] for i in ids if i != END)


def table(names, group, L):
    return {names[g]: dict(n=int((group == g).sum()), accuracy=round(float(L[group == g, 4].mean()), 4),
                           answer_loss=round(float(L[group == g, 2].sum() / L[group == g, 3].sum()), 4),
                           question_loss=round(float(L[group == g, 0].sum() / L[group == g, 1].sum()), 4)) for g in np.unique(group)}


def live_lens(net, dev):
    """interp/hooks.py's Lens on the model as it is now, without a file."""
    from hooks import Lens
    lens = Lens.__new__(Lens)
    lens.net, lens.c, lens.dev = net, net.c, dev
    lens.pieces, lens.index, lens.words = PIECES, INDEX, WORDS
    return lens


class Measure:
    def __init__(self, mx, probes, dev):
        self.mx, self.dev, self.spacing, self.pools = mx, dev, spacing_rows(), {}
        self.probes = probes  # a Row: the held-out questions themselves
        self.kind = self.probes.kind.astype(int)
        self.cell = self.kind * 3 + np.tile(np.repeat(np.arange(3), [PER_KIND // 3 + (d < PER_KIND % 3) for d in range(3)]), len(self.kind) // PER_KIND)
        self.cells = [f"{n}|{d}" for n in mx.kinds for d in ("easy", "medium", "hard")]

    def quick(self, net):
        """Accuracy and loss on every probe, the spacing probe and each pool's probes."""
        L = Ev.losses(net, self.probes, np.arange(len(self.kind)), self.dev)
        out = dict(by_kind=table(self.mx.kinds, self.kind, L), by_cell=table(self.cells, self.cell, L))
        out["all_kinds"] = {m: round(float(np.mean([v[m] for v in out["by_kind"].values()])), 4) for m in ("accuracy", "answer_loss", "question_loss")}
        Ls = Ev.losses(net, self.spacing, np.arange(self.spacing.n), self.dev)
        out["spacing"] = {k: v["accuracy"] for k, v in table(self.spacing.kinds, self.spacing.kind, Ls).items()}
        out["pools"] = {}
        for name, pool in self.mx.pools.items():
            if name not in self.pools:
                self.pools[name] = Row(self.mx, pool[5])
            got = Ev.losses(net, self.pools[name], np.arange(len(pool[5])), self.dev)
            out["pools"][f"pool:{name}"] = dict(n=len(got), accuracy=round(float(got[:, 4].mean()), 4), answer_loss=round(float(got[:, 2].sum() / got[:, 3].sum()), 4))
        return out

    def full(self, net, d):
        """The model's own replies, and the light map."""
        P = self.probes
        pick = np.concatenate([np.where(self.kind == k)[0][np.linspace(0, PER_KIND - 1, REPLIES).astype(int)] for k in np.unique(self.kind)])
        replies = {}
        for j, (ok, _, row) in zip(pick, Ev.greedy(net, P, pick, self.dev, END, batch=512)):
            q, s = P.question(j), int(P.sep[j])
            replies.setdefault(self.mx.kinds[self.kind[j]], []).append(dict(q=text(q[:s]), answer=text(q[s + 1:]), model=text(row), right=bool(ok)))
        sp = self.spacing
        show = np.linspace(0, sp.n - 1, 64).astype(int)
        replies["spacing"] = [dict(q=text(sp.rows[i][:sp.sep[i]]), answer=text(sp.rows[i][sp.sep[i] + 1:]), model=text(r), right=bool(ok))
                              for i, (ok, _, r) in zip(show, Ev.greedy(net, sp, show, self.dev, END, batch=512))]
        (d / "replies.json").write_text(json.dumps(replies, indent=0))
        light_map(d, [P.question(j) for k in np.unique(self.kind) for j in np.where(self.kind == k)[0][np.linspace(0, PER_KIND - 1, MAP).astype(int)]],
                  live_lens(net, self.dev), self.dev)


def light_map(d, rows, lens, dev):
    nl, nh, width = lens.c.n_layer, lens.c.n_head, 4 * lens.c.d
    which = [np.sort(np.random.default_rng(100 + l).choice(width, min(NEURONS, width), replace=False)) for l in range(nl)]
    looks, count = torch.zeros(nl, nh, 5, device=dev), 0
    fire, where = [[] for _ in range(nl)], []
    digit = torch.tensor([len(p) == 1 and p.isdigit() for p in PIECES], device=dev)
    rows = sorted(rows, key=len)
    for at in range(0, len(rows), 32):
        part = rows[at:at + 32]
        t = lens.run_ids(part, keep=("pattern", "mlp"))
        real = torch.arange(t.ids.shape[1], device=dev)[None] < torch.tensor(t.length, device=dev)[:, None]
        real[:, 0] = False
        eye = torch.arange(t.ids.shape[1], device=dev)
        dig = digit[t.ids]
        for l in range(nl):
            p = t.pattern[l]
            here = p.diagonal(dim1=2, dim2=3)
            before = torch.nn.functional.pad(p.diagonal(offset=-1, dim1=2, dim2=3), (1, 0))
            spread = -(p.clamp_min(1e-9).log() * p).sum(-1)
            for i, v in enumerate((here, before, p[..., 0], (p * dig[:, None, None]).sum(-1), spread)):
                looks[l, :, i] += (v * real[:, None]).sum((0, 2))
            fire[l].append(t.mlp[l][real][:, torch.from_numpy(which[l]).to(dev)].float().cpu())
        count += int(real.sum())
        where += [(at + b, int(j)) for b, j in real.nonzero().tolist()]
    heads = {f"{l}.{h}": dict(zip(("itself", "piece_before", "first_piece", "digits", "spread_nats"), (round(x, 3) for x in (looks[l, h] / count).tolist())))
             for l in range(nl) for h in range(nh)}
    neurons = {}
    for l in range(nl):
        top = torch.cat(fire[l]).topk(8, 0)
        for j, n in enumerate(which[l]):
            neurons[f"{l}.{n}"] = [dict(value=round(v, 2), at=text(rows[where[i][0]][max(0, where[i][1] - 8):where[i][1]]) + " [" + PIECES[rows[where[i][0]][where[i][1]]] + "]")
                                   for v, i in zip(top.values[:, j].tolist(), top.indices[:, j].tolist())]
    (d / "map.json").write_text(json.dumps(dict(heads=heads, neurons=neurons), indent=0))

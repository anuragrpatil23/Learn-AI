"""A 3D position for every MLP neuron: ten slabs, one per layer, and inside a slab neurons that fire together sit
together (learn-ai experiment 5, the app).

  uv venv -p 3.12 .venv-layout && uv pip install -p .venv-layout/bin/python umap-learn scikit-learn matplotlib torch
  .venv-chat/bin/python interp/layout_acts.py      # once: the activations
  .venv-layout/bin/python interp/layout.py         # writes out/app/layout_function.json, layout_structure.json, layout_regions.json

How: closeness is the correlation of two neurons' activations over 119,959 positions. Each layer gets its own 2D UMAP,
started from where the layer before put the neurons it correlates with most, then turned to fit that layer (Procrustes),
so related regions sit roughly in line. The points are then spread to fill the slab. k-means on them gives the regions.
Neurons that hardly ever fire (the map's "silent" group) go on the rim, as their correlations mean little.
Names come from half the questions and are checked on the other half.
"""
import json, pathlib, sys, warnings

import numpy as np
import torch
import umap
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parent.parent
MAP, OUT, CACHE = ROOT / "interp/out/map", ROOT / "interp/out/app", ROOT / "data/interp"
LAYERS, W, REGIONS = 10, 2048, 7       # regions per layer, the silent rim apart
FILL = 0.7                             # how far points move towards an even spread over the slab
HIGH = 0.875                           # height of a slab against its width
rng = np.random.default_rng(0)
Z = np.linspace(0.8, -0.8, LAYERS)     # layer 0 in front
SIZE = np.sqrt(1 - (np.abs(Z) / 1.15) ** 2)      # slabs shrink towards both ends, so the stack is rounded


def unit(A):
    A = A - A.mean(1, keepdim=True)
    return A / A.norm(dim=1, keepdim=True).clamp_min(1e-6)


def even_disc(x, steps=300):
    """Move points to an even filling of the unit disc, each by little: match sorted shadows along random lines."""
    n = len(x)
    i = np.arange(n)
    r, a = np.sqrt((i + 0.5) / n), i * np.pi * (3 - 5 ** 0.5)
    disc = np.c_[r * np.cos(a), r * np.sin(a)]
    x = x.copy()
    for _ in range(steps):
        t = rng.random() * np.pi
        Q = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        s, d = x @ Q, disc @ Q
        move = np.zeros_like(s)
        for k in range(2):
            o = np.argsort(s[:, k])
            move[o, k] = np.sort(d[:, k]) - s[o, k]
        x += 0.5 * move @ Q.T
    return x


def slabs(A, silent):
    flat = np.zeros((LAYERS, W, 2))
    prev = None
    for l in range(LAYERS):
        live = np.where(~silent[l])[0] if silent[l].sum() >= 50 else np.arange(W)
        U = A[l * W + torch.from_numpy(live)]
        far = (1 - U @ U.T).clamp_min(0).numpy()
        np.fill_diagonal(far, 0)
        target = None
        if prev is not None:
            pa, pxy = prev
            v, i = (U @ pa.T).topk(10, 1)                 # the ten neurons of the layer before it follows most
            w = (v.clamp_min(1e-3) ** 2).numpy()
            target = (pxy[i.numpy()] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
        start = "spectral" if target is None else (target * 10 + rng.normal(0, 0.1, target.shape)).astype(np.float32)
        x = umap.UMAP(n_components=2, n_neighbors=25, min_dist=0.2, metric="precomputed", init=start, random_state=0).fit_transform(far)
        x = x - np.median(x, 0)
        d = np.linalg.norm(x, axis=1)
        q = np.quantile(d, 0.98)
        x = x * np.minimum(1, q / np.maximum(d, 1e-9))[:, None] / q
        if target is not None:                            # turn or mirror it to fit the layer before
            u, _, vt = np.linalg.svd(x.T @ (target - target.mean(0)))
            x = x @ (u @ vt)
        x = (1 - FILL) * x + FILL * even_disc(x)
        x *= np.sqrt(len(live) / W)
        flat[l, live] = x
        rest = np.setdiff1d(np.arange(W), live)
        if len(rest):
            rr = np.sqrt(rng.uniform(len(live) / W + 0.01, 1, len(rest)))
            an = rng.random(len(rest)) * 2 * np.pi
            flat[l, rest] = np.c_[rr * np.cos(an), rr * np.sin(an)]
        prev = (U, x)
        print("layer", l, "laid out", flush=True)
    return flat


def place(flat):
    p = np.zeros((LAYERS, W, 3))
    p[..., 0], p[..., 1] = flat[..., 0] * SIZE[:, None], flat[..., 1] * SIZE[:, None] * HIGH
    p[..., 2] = Z[:, None]
    return p.reshape(-1, 3)


def checks(A, flat, silent):
    inside, line, ch = [], [], []
    for l in range(LAYERS):
        live = np.where(~silent[l])[0]
        s = rng.choice(live, 400, replace=False)
        U = A[l * W + torch.from_numpy(live)]
        near = (A[l * W + torch.from_numpy(s)] @ U.T).topk(16, 1).indices[:, 1:].numpy()
        d = ((flat[l, s][:, None] - flat[l, live][None]) ** 2).sum(-1)
        close = np.argsort(d, 1)[:, 1:101]
        inside.append(np.mean([len(set(a) & set(b)) / 15 for a, b in zip(near, close)]))
        if l:
            lp = np.where(~silent[l - 1])[0]
            best = lp[(A[l * W + torch.from_numpy(s)] @ A[(l - 1) * W + torch.from_numpy(lp)].T).argmax(1).numpy()]
            line.append(np.linalg.norm(flat[l, s] - flat[l - 1, best], axis=1).mean())
            ch.append(np.linalg.norm(flat[l, s] - flat[l - 1, rng.choice(lp, 400)], axis=1).mean())
    print("of the 15 most alike in its layer, share among its 100 nearest:", np.round(inside, 2), "chance about", round(100 / W, 2))
    print("sideways distance to its best match one slab earlier:", np.round(line, 2), "| to a random neuron:", np.round(ch, 2))


def follow(d, silent):
    """Correlation of every neuron with every plain fact, on each half of the questions. Kept in data/interp for reruns."""
    from layout_facts import facts, say
    f = CACHE / "layout_facts.npz"
    if f.exists() and "again" not in sys.argv:
        c = np.load(f)
        return [str(n) for n in c["names"]], [c["a"], c["b"]], c["ff"]
    at = d["at"]
    names, F = facts(json.loads((MAP / "questions.json").read_text()), at)
    n = F.sum(0)
    keep = [i for i in range(len(names)) if 400 <= n[i] and say(names[i])]
    names, F = [names[i] for i in keep], torch.from_numpy(F[:, keep]).float()
    half = torch.from_numpy(at[:, 0] % 2 == 0)
    raw = torch.from_numpy(d["acts"]).float().T
    C = [(unit(raw[:, h]) @ unit(F[h].T).T).numpy() for h in (half, ~half)]
    ff = (unit(F.T) @ unit(F.T).T).numpy()
    np.savez(f, names=np.array(names), a=C[0], b=C[1], ff=ff)
    return names, C, ff


if __name__ == "__main__":
    from layout_facts import say, family
    silent = np.array([x["group"] == "silent" for x in json.loads((MAP / "neurons.json").read_text())]).reshape(LAYERS, W)
    f = CACHE / "layout_slabs.npy"
    d = np.load(CACHE / "layout_acts.npz")            # read only when asked for
    if not f.exists() or "again" in sys.argv:
        A = unit(torch.from_numpy(d["acts"]).float().T)
        np.save(f, slabs(A, silent))
        checks(A, np.load(f), silent)
        del A
    flat = np.load(f)
    names, C, ff = follow(d, silent)
    words = sorted({say(n) for n in names})
    of = np.array([words.index(say(n)) for n in names])

    def best(c):
        """The fact each neuron follows most, in plain words, if it follows any (correlation of at least 0.1)."""
        k = c.argmax(1)
        return np.where(c[np.arange(len(c)), k] >= 0.1, of[k], -1)

    B = [best(c) for c in C]
    print("neurons that follow some fact:", round(float((B[0] >= 0).mean()), 2), "| same fact on the other half:", round(float((B[0] == B[1])[B[0] >= 0].mean()), 2))
    fams = sorted({family(w) for w in words})
    fof = np.array([fams.index(family(w)) for w in words])
    G = [np.where(b >= 0, fof[b], -1) for b in B]
    regions = []
    share = lambda b, w: np.bincount(b[b >= 0], minlength=len(words))[w] / max(len(b), 1)
    allw = np.arange(len(words))
    for l in range(LAYERS):
        rim = silent[l] if silent[l].sum() >= 50 else np.zeros(W, bool)
        lab = np.full(W, -1)
        lab[~rim] = KMeans(REGIONS, n_init=10, random_state=0).fit_predict(flat[l, ~rim])
        b0, b1 = (b[l * W:(l + 1) * W] for b in B)
        base = share(b0[~silent[l]], allw)
        g0, g1 = (g[l * W:(l + 1) * W] for g in G)
        fshare = lambda g, m: np.bincount(g[m & (g >= 0)], minlength=len(fams)) / max(m.sum(), 1)
        fbase = fshare(g0, ~silent[l])
        found = []
        for r in range(REGIONS):
            m = (lab == r) & ~silent[l]
            s0, s1 = share(b0[m], allw), share(b1[m], allw)
            score = np.where(s0 >= 0.06, s0 * np.log2(np.maximum(s0, 1e-9) / np.maximum(base, 1e-9)), 0)      # common here, and more than in the layer
            found.append((score, s0, s1, r))
        used = set()
        for score, s0, s1, r in sorted(found, key=lambda t: -t[0].max()):
            o = [i for i in np.argsort(-score) if score[i] > 0.04 and s1[i] > 0.6 * s0[i]]
            o = [i for i in o if i not in used] or o
            pick = o[:1] + [i for i in o[1:2] if score[i] > 0.5 * score[o[0]]]
            used |= set(pick[:1])
            live = (lab == r) & ~silent[l]
            f0, f1 = fshare(g0, live), fshare(g1, live)
            lift = np.where((f0 >= 0.1) & (f0 >= 1.25 * fbase) & (f1 >= 1.25 * fbase), f0 - fbase, 0)
            nxt = [words[i][8:-1] for i in o if family(words[i]) == "the next digit"]
            name = ", ".join(words[i] for i in pick)
            if len(nxt) >= 2:
                name = "next digit is " + ", ".join(nxt[:-1]) + " or " + nxt[-1]
            elif not name:
                name = "mixed, some " + {"type of question": "question types", "the next digit": "next digits", "place in the question": "places in the question"}.get(fams[lift.argmax()], fams[lift.argmax()]) if lift.max() > 0 else "mixed"
            regions.append(dict(layer=l, name=name, fam={fams[i]: [round(float(f0[i]), 2), round(float(f1[i]), 2), round(float(fbase[i]), 2)] for i in np.argsort(-f0)[:3]}, n=np.where(lab == r)[0] + l * W,
                                why=[(words[i], round(float(s0[i]), 2), round(float(s1[i]), 2), round(float(base[i]), 2)) for i in np.argsort(-score)[:5] if score[i] > 0]))
        if rim.any():
            regions.append(dict(layer=l, name="hardly ever fires", fam={}, n=np.where(rim)[0] + l * W, why=[]))
    try:
        holds = json.loads((ROOT / "interp/layout_holds.json").read_text())
    except FileNotFoundError:
        holds = [""] * LAYERS
    OUT.mkdir(parents=True, exist_ok=True)
    i = np.arange(W)
    rad, an = np.sqrt((i + 0.5) / W), i * np.pi * (3 - 5 ** 0.5)
    plain = np.repeat(np.c_[rad * np.cos(an), rad * np.sin(an)][None], LAYERS, 0)      # in index order, which means nothing
    gap = abs(Z[1] - Z[0])
    turn = np.arange(8) / 8 * 2 * np.pi
    heads = [[1.15 * SIZE[l] * np.cos(t), 1.15 * SIZE[l] * HIGH * np.sin(t), Z[l] + gap / 2] for l in range(LAYERS) for t in turn]
    r4 = lambda x: np.round(np.asarray(x, float), 4).tolist()
    for which, fl in (("function", flat), ("structure", plain)):
        p = place(fl)
        mid = lambda r: p[r["n"]][p[r["n"]][:, 1].argmax()] if r["name"] == "hardly ever fires" else p[r["n"]].mean(0)   # a ring's label goes on the ring
        rs = [dict(id=k, layer=r["layer"], name=r["name"], center=r4(mid(r)), size=len(r["n"]), neurons=r["n"].tolist()) for k, r in enumerate(regions)]
        ls = [dict(layer=l, regions=[k for k, r in enumerate(regions) if r["layer"] == l],
                   region_names=[r["name"] for r in regions if r["layer"] == l], what_it_holds=holds[l]) for l in range(LAYERS)]
        (OUT / f"layout_{which}.json").write_text(json.dumps(dict(positions=r4(p), regions=rs, layers=ls, heads=r4(heads)), separators=(",", ":")))
    (OUT / "layout_regions.json").write_text(json.dumps([dict(id=k, layer=r["layer"], name=r["name"], size=len(r["n"]),
        evidence=[dict(fact=a, share_of_region=b, on_other_half=c, share_of_layer=e) for a, b, c, e in r["why"]]) for k, r in enumerate(regions)], indent=1))
    for r in regions:
        print(r["layer"], len(r["n"]), "|", r["name"], "|", r["why"][:3], r["fam"])
    for l in range(LAYERS):
        b = B[0][l * W:(l + 1) * W][~silent[l]]
        print("layer", l, "follows a plain fact", round(float((b >= 0).mean()), 2),
              {fams[k]: round(float((fof[b[b >= 0]] == k).sum() / len(b)), 3) for k in range(len(fams))})

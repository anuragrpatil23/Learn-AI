"""What every head and neuron of the 30M maths model responds to (learn-ai experiment 5, the map).

  .venv-chat/bin/python interp/map_units.py [questions per kind, default 75]

Reads test questions (interpolate split, every kind equally), with their right answers after <sep>.
Writes out/map/: heads.json (patterns; head_cutout.py gives how much each matters), neurons.json, neuron_labels.json, questions.json, summary.json.
"""
import collections, json, pathlib, sys, time

import numpy as np
import torch

from hooks import Lens, ROOT, PAD
from mapdata import sample, structure, show

OUT = ROOT / "interp" / "out" / "map"
PER_KIND = int(sys.argv[1]) if len(sys.argv) > 1 else 75
def head_targets(ids, p, st, start, place):
    """For each pattern, a T x T bool: does `to` (row) see `from` (column) as a target of that pattern?"""
    T = len(ids)
    a = np.arange(T)
    to, fr = a[:, None], a[None]
    ids = np.array(ids)
    before = fr < to
    same = (ids[:, None] == ids[None]) & before
    prev = np.concatenate([[-1], ids[:-1]])
    dig = st["a digit"]
    num = np.where(dig, np.cumsum(start), -1)         # which number each digit belongs to
    own = (num[:, None] == num[None]) & dig[:, None]
    sep = p.index("<sep>")
    words = st["a word"]
    return {
        "itself": fr == to,
        "the previous piece": fr == to - 1,
        "two pieces back": fr == to - 2,
        "three pieces back": fr == to - 3,
        "the first piece": (fr == 0) & before,
        "the same piece earlier": same,
        "the piece after an earlier copy of this one": (prev[None] == ids[:, None]) & (fr <= to) & (fr > 0),
        "earlier digits of its own number": own & before,
        "the first digit of its own number": own & before & start[None],
        "digits of other numbers": dig[None] & before & ~own,
        "the first digit of other numbers": start[None] & before & ~own,
        "operators": st["an operator"][None] & before,
        "the space before a number": st["the space before a number"][None] & before,
        "other spaces": ((ids == ids_space)[None] & ~st["the space before a number"][None]) & before,
        "<sep>": (fr == sep) & before,
        "words": words[None] & before,
        "single letters": st["a single letter"][None] & before,
        "brackets, commas and stops": np.isin(p, list("(),.?:"))[None] & before,
    }


L = Lens()
C = L.c
ids_space = L.index[" "]
t0 = time.time()
Q = sample(PER_KIND)
pieces = [[L.pieces[i] for i in ids] for _, ids in Q]
OUT.mkdir(parents=True, exist_ok=True)
kinds = sorted({k for k, _ in Q})
facts = [structure(p) for p in pieces]
snames = list(facts[0][0])

# features a neuron can be labelled by: (type, value) columns
V = len(L.pieces)
F_n = 3 * V + len(snames)          # this piece | the piece before | the piece after | structure
K_n = len(kinds)


def features(b, T):
    """B*T x F_n float matrix, and the kind of each question."""
    m = np.zeros((len(b), T, F_n), np.float32)
    for r, j in enumerate(b):
        ids = np.array(Q[j][1]); n = len(ids); a = np.arange(n)
        m[r, a, ids] = 1
        m[r, a[1:], V + ids[:-1]] = 1
        m[r, a[:-1], 2 * V + ids[1:]] = 1
        for s, name in enumerate(snames):
            m[r, a, 3 * V + s] = facts[j][0][name]
    return torch.from_numpy(m)


names = head_targets(Q[0][1], pieces[0], *facts[0])
P = list(names)
WHERE = ["question", "answer"]     # answer: from <sep> on, where the model writes
mass = torch.zeros(2, len(P), C.n_layer, C.n_head)
flat = torch.zeros(2, len(P))      # the same if it looked evenly at everything to the left
have = torch.zeros(2, len(P))
N = 4 * C.d
best = [torch.full((N, 20), -9.0, device=L.dev) for _ in range(C.n_layer)]
best_at = [torch.zeros((N, 20), dtype=torch.long, device=L.dev) for _ in range(C.n_layer)]
wsum = torch.zeros(C.n_layer, N, F_n, device=L.dev)     # activation (above 0) summed where each feature holds
ksum = torch.zeros(C.n_layer, N, K_n, device=L.dev)
tot = torch.zeros(C.n_layer, N, device=L.dev)
fcount, npos = torch.zeros(F_n), 0
store = [[] for _ in range(C.n_layer)]                  # a thin sample of activations, for density
order = sorted(range(len(Q)), key=lambda j: len(Q[j][1]))
BS = 48
for s in range(0, len(order), BS):
    b = order[s:s + BS]
    t = L.run_ids([Q[j][1] for j in b], keep=("pattern", "mlp"))
    T = t.ids.shape[1]
    real = (t.ids != PAD)
    # heads
    tg = np.zeros((len(b), len(P), T, T), np.float32)
    part = np.zeros((2, len(b), T), np.float32)
    for r, j in enumerate(b):
        n = len(Q[j][1]); sp = pieces[j].index("<sep>")
        for m, x in enumerate(head_targets(Q[j][1], pieces[j], *facts[j]).values()):
            tg[r, m, :n, :n] = x
        part[0, r, 1:sp] = 1
        part[1, r, sp:n - 1] = 1
    tg, part = torch.from_numpy(tg).to(L.dev), torch.from_numpy(part).to(L.dev)
    exists = (tg.sum(-1) > 0).float()                   # only count positions that have such a target
    w = torch.einsum("wbt,bmt->wbmt", part, exists)
    even = tg.sum(-1) / torch.arange(1, T + 1, device=L.dev)
    flat += torch.einsum("wbmt,bmt->wm", w, even).cpu()
    have += w.sum((1, 3)).cpu()
    for l in range(C.n_layer):
        got = torch.einsum("bhtf,bmtf->bmht", t.pattern[l], tg)
        mass[:, :, l] += torch.einsum("wbmt,bmht->wmh", w, got).cpu()
    # neurons
    f = features(b, T).to(L.dev)
    fcount += f.sum((0, 1)).cpu(); npos += int(real.sum())
    kid = torch.tensor([kinds.index(Q[j][0]) for j in b], device=L.dev)
    for l in range(C.n_layer):
        a = t.mlp[l].masked_fill(~real[:, :, None], -9.0)
        v, at = a.max(1)                                # each question counts once: its highest position
        code = torch.tensor(b, device=L.dev)[:, None] * 1000 + at
        v2, c2 = torch.cat([best[l], v.T], 1), torch.cat([best_at[l], code.T], 1)
        top = v2.topk(20, 1)
        best[l], best_at[l] = top.values, c2.gather(1, top.indices)
        pos = a.clamp_min(0)
        wsum[l] += pos.flatten(0, 1).T @ f.flatten(0, 1)
        q = pos.sum(1)
        ksum[l].index_add_(1, kid, q.T)
        tot[l] += q.sum(0)
        store[l].append(a[real][::7].half().cpu())
print(f"read {len(Q)} questions, {npos} pieces, in {time.time() - t0:.0f}s", flush=True)

heads = []
for l in range(C.n_layer):
    for h in range(C.n_head):
        sc, ev = {}, {}
        for w in range(2):
            sc[WHERE[w]] = {p: round(float(mass[w, m, l, h] / have[w, m].clamp_min(1)), 3) for m, p in enumerate(P)}
            ev[WHERE[w]] = {p: float(flat[w, m] / have[w, m].clamp_min(1)) for m, p in enumerate(P)}
        lab = []
        for w in WHERE:
            # the pattern with the most attention beyond what an even look would give it
            top = sorted(P, key=lambda p: ev[w][p] - sc[w][p])
            p1 = top[0]
            more = sc[w][p1] - ev[w][p1]
            lab.append((p1, sc[w][p1], more))
        say = lambda x: (f"{x[0]} ({x[1]:.0%})" if x[2] >= 0.15 else "no clear pattern")
        heads.append(dict(layer=l, head=h, label=f"looks at: {say(lab[0])}" + (f"; while answering: {say(lab[1])}" if lab[0][0] != lab[1][0] or (lab[0][2] < .15) != (lab[1][2] < .15) else ""),
                          looks_at_question=lab[0][0], looks_at_answer=lab[1][0],
                          scores=sc["question"], scores_answer=sc["answer"]))
evenly = {w: {p: round(v, 3) for p, v in ev[w].items()} for w in WHERE}
(OUT / "heads.json").write_text(json.dumps(heads, indent=1))
print(f"heads done, {time.time() - t0:.0f}s", flush=True)

# ---- neuron labels
fname = [("this", p) for p in L.pieces] + [("before", p) for p in L.pieces] + [("after", p) for p in L.pieces] + [("what", n) for n in snames]
base = (fcount / npos).numpy()
kbase = np.array([sum(len(q) for k2, q in Q if k2 == k) for k in kinds]) / npos
E_unit = L.net.embed.weight / L.net.embed.weight.norm(dim=1, keepdim=True)
neurons, labels, groups = [], [], collections.Counter()


def phrase(i):
    t, v = fname[i]
    return {"this": f"on {show(v)}", "before": f"just after {show(v)}", "after": f"just before {show(v)}", "what": f"on {v}"}[t]


for l in range(C.n_layer):
    acts = torch.cat(store[l]).float()                  # sampled positions x neurons
    mx = best[l][:, 0].cpu()
    dens = (acts > 0.1 * mx).float().mean(0).numpy()
    bl, ba = best[l].cpu().numpy(), best_at[l].cpu().numpy()
    share = (wsum[l] / tot[l][:, None]).cpu().numpy()
    kshare = (ksum[l] / tot[l][:, None]).cpu().numpy()
    push = (L.net.blocks[l].down.weight.T @ E_unit.T).topk(3, 1).indices.cpu().numpy()
    labels.append([])
    for n in range(N):
        hit = np.zeros(F_n); kc = collections.Counter(); ex = []
        for v, c in zip(bl[n], ba[n]):
            j, pos = int(c) // 1000, int(c) % 1000
            ids = Q[j][1]
            hit[ids[pos]] += 1
            if pos: hit[V + ids[pos - 1]] += 1
            if pos + 1 < len(ids): hit[2 * V + ids[pos + 1]] += 1
            for s, name in enumerate(snames):
                hit[3 * V + s] += facts[j][0][name][pos]
            kc[Q[j][0]] += 1
            ex.append({"q": j, "pos": pos, "act": round(float(v), 2), "piece": L.pieces[ids[pos]]})
        hit /= 20
        score = np.where(hit >= 0.5, hit ** 2 * np.log2(np.maximum(hit, 1e-9) / np.maximum(base, 1e-6)), 0)
        i1 = int(score.argmax())
        if score[i1] <= 0 or bl[n, 0] < 0.1:
            lab, g, i1 = ("hardly ever fires", "silent", None) if bl[n, 0] < 0.1 else ("mixed: no one piece or place in its top 20", "mixed", None)
        else:
            lab = f"{phrase(i1)} ({int(round(hit[i1] * 20))} of 20)"
            g = {"this": "one piece", "before": "what came just before", "after": "what comes next", "what": "a kind of place"}[fname[i1][0]]
            # a second fact, of a different type, if it adds something
            s2 = score.copy()
            same_type = [i for i in np.nonzero(score)[0] if fname[i][0] == fname[i1][0]]
            s2[same_type] = 0
            i2 = int(s2.argmax())
            if hit[i2] >= 0.7 and s2[i2] > 1.0:
                lab += f", {phrase(i2)} ({int(round(hit[i2] * 20))})"
        k1, kn = kc.most_common(1)[0]
        if kn >= 12:
            lab += f"; in {k1.replace('__', ': ').replace('_', ' ')} ({kn})"
        groups[(l, g)] += 1
        neurons.append(dict(layer=l, index=n, label=lab, group=g, max=round(float(mx[n]), 2), density=round(float(dens[n]), 4),
                            share=None if i1 is None else round(float(share[n, i1]), 3),
                            kind_top=k1, kind_top_count=kn, kind_share=round(float(kshare[n].max()), 3),
                            pushes=[L.pieces[i] for i in push[n]], top_examples=ex))
        labels[-1].append(lab)
# written together, at the end: q and pos in neurons.json point into questions.json
(OUT / "questions.json").write_text(json.dumps([{"kind": k, "pieces": p} for (k, _), p in zip(Q, pieces)]))
(OUT / "neurons.json").write_text(json.dumps(neurons))
(OUT / "neuron_labels.json").write_text(json.dumps({"labels": labels}))
(OUT / "summary.json").write_text(json.dumps(dict(questions=len(Q), pieces=npos,
    even_look=evenly, neuron_groups_by_layer=[{g: groups[(l, g)] for g in ("one piece", "what came just before", "what comes next", "a kind of place", "mixed", "silent")} for l in range(C.n_layer)]), indent=1))
print(f"all done, {time.time() - t0:.0f}s")

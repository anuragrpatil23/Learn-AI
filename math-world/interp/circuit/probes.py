"""Is the first number readable, layer by layer, and does the same reader work in both forms?
A ridge reader (one-hot target) trained on half the second numbers, tested on the other half."""
import json, random
from common import *
torch.set_num_threads(4); net = get_model(); random.seed(0)
B = random.sample(range(10, 100), 80); random.shuffle(B); tr, te = B[:40], B[40:]
def acts(form, bs):
    X, y = {}, []
    for sg in "+-":
        qs = [(a, b) for a in range(1, 10) for b in bs]
        s = torch.tensor([ids("What is " + form.format(a=a, s=sg, b=b) + "?") for a, b in qs], device=DEV)
        _, c = run(net, s, keep=True); pass
        tight = " " not in form; at = {"first": 4, "before sign": 4 if tight else 5, "sign": 5 if tight else 6, "end mark": s.shape[1]-2, "sep": s.shape[1]-1}
        for p, i in at.items():
            for l in range(11): X.setdefault((p, l), []).append(c["resid"][l][:, i].float().cpu().double())
        y += [a - 1 for a, _ in qs]
    return {k: torch.cat(v) for k, v in X.items()}, torch.tensor(y)
def fit(X, y, k, lam=1.0):
    m, sd = X.mean(0), X.std() + 1e-6; Z = (X - m) / sd
    W = torch.linalg.solve(Z.T @ Z + lam * torch.eye(Z.shape[1], dtype=Z.dtype), Z.T @ (F.one_hot(y, k).double() - 1/k))
    return lambda V: (((V - m) / sd) @ W).argmax(-1)
forms = {"4 + 3": "{a} {s} {b}", "4+3": "{a}{s}{b}"}
A = {f: (acts(t, tr), acts(t, te)) for f, t in forms.items()}
res = []
print("share right (chance 0.11): reader trained>tested"); print("place     layer  spaces>spaces  tight>tight  spaces>tight")
for p in ("first", "before sign", "sign", "end mark", "sep"):
    for l in range(11):
        R = {f: fit(A[f][0][0][p, l], A[f][0][1], 9) for f in forms}; r = []
        for a, b in (("4 + 3", "4 + 3"), ("4+3", "4+3"), ("4 + 3", "4+3")):
            V, v = A[b][1]; r.append(round((R[a](V[p, l]) == v).double().mean().item(), 3))
        res.append(dict(reads="first number", place=p, layer=l, spaces=r[0], tight=r[1], spaces_reader_on_tight=r[2])); print(f"{p:12}{l:>4} {r[0]:>12.2f}{r[1]:>13.2f}{r[2]:>14.2f}")
# is this piece a space; was there a space just before the sign (read at sign, second, end mark)
import numpy as np
D = ROOT/"data/prepared/interpolate"; tok = np.memmap(D/"tokens.bin", dtype=np.uint16, mode="r"); off = np.load(D/"offsets.npy"); sp = INDEX[" "]
X = {l: [] for l in range(11)}; y = []; q = []
for n, i in enumerate(random.sample(range(len(off)-1), 200)):
    s = torch.tensor(np.array(tok[off[i]:off[i+1]], dtype=np.int64)[None], device=DEV)
    _, c = run(net, s, keep=True); y += (s[0] == sp).long().tolist(); q += [n] * s.shape[1]
    for l in range(11): X[l].append(c["resid"][l][0].float().cpu().double())
y, q = torch.tensor(y), torch.tensor(q)
print("is this piece a space (balanced share right, chance 0.5)")
for l in range(11):
    Z = torch.cat(X[l]); t = q < 100; g = fit(Z[t], y[t], 2)(Z[~t]) == y[~t]
    s = ((g[y[~t] == 1].double().mean() + g[y[~t] == 0].double().mean())/2).item()
    res.append(dict(reads="is a space", layer=l, share=round(s, 3))); print(l, round(s, 3))
(OUT/"probes.json").write_text(json.dumps(res, indent=1))

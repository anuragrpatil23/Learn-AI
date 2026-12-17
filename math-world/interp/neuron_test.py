"""Do the neurons that stand apart on '4+3' cause the failure? Set them to their value in '4 + 3' and see (learn-ai experiment 5)."""
import json
import torch
from hooks import Lens, ROOT
OUT = ROOT / "interp/out/map"
L = Lens()
qs = [(a, b) for a in range(2, 10) for b in range(1, 10)]
def go(fmt, edit=None):
    return L.run([fmt.format(a, b) for a, b in qs], edit=edit)
tight, spaced = go("What is {}+{}?"), go("What is {} + {}?")
pt = dict(op=5, b=6, sep=8); ps = dict(op=6, b=8, sep=10)
assert [tight.pieces[i] for i in pt.values()] == ["+", "1", "<sep>"] and [spaced.pieces[i] for i in ps.values()] == ["+", "1", "<sep>"]
want = torch.tensor([L.index[str(a + b)[0]] for a, b in qs], device=L.dev)
second = torch.tensor([L.index[str(b)] for a, b in qs], device=L.dev)
def score(t):
    lp = t.logits[:, -1].log_softmax(-1); g = lp.argmax(-1)
    return dict(right=round(float((g == want).float().mean()), 3), says_b=round(float((g == second).float().mean()), 3),
                right_logprob=round(float(lp.gather(1, want[:, None]).mean()), 2))
def swap(units):
    def edit(site, l, x):
        u = [(w, i) for w, ll, i in units if ll == l]
        if site != "mlp" or not u: return
        x = x.clone()
        for w, i in u: x[:, pt[w], i] = spaced.mlp[l][:, ps[w], i]
        return x
    return edit
picked = [(n["at"], n["layer"], n["index"]) for n in json.loads((OUT / "sums_contrast.json").read_text())["neurons"]]
R = {"tight, untouched": score(tight), "spaced, untouched": score(spaced)}
R["3.623 at +"] = score(go("What is {}+{}?", swap([("op", 3, 623)])))
R["8.1640 at b"] = score(go("What is {}+{}?", swap([("b", 8, 1640)])))
R["both"] = score(go("What is {}+{}?", swap([("op", 3, 623), ("b", 8, 1640)])))
R[f"all {len(picked)} stand-out neurons"] = score(go("What is {}+{}?", swap(picked)))
for w in pt:   # every neuron at one place, as the ceiling
    for l0 in (0, 3, 6):
        ls = range(l0, min(l0 + 4, 10)) if l0 == 6 else range(l0, l0 + 3)
        R[f"every neuron at {w}, layers {ls[0]}-{ls[-1]}"] = score(go("What is {}+{}?", (lambda s, l, x, w=w, ls=ls: None if s != "mlp" or l not in ls else torch.cat([x[:, :pt[w]], spaced.mlp[l][:, ps[w]][:, None], x[:, pt[w] + 1:]], 1))))
for k, v in R.items(): print(k, v)
(OUT / "neuron_test.json").write_text(json.dumps(R, indent=1))

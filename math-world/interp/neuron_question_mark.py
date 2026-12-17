"""Which layer 3 neurons at the "?" carry the fix for 4+3? (learn-ai experiment 5)
Ranks them by slope x difference on half the sums, then copies the top ones from "4 + 3" on the other half."""
import json
import torch
from hooks import Lens, ROOT
OUT = ROOT / "interp/out/map"; LAYER = 3
L = Lens(); N = json.loads((OUT / "neurons.json").read_text())[LAYER * 2048:(LAYER + 1) * 2048]
qs = [(a, b) for a in range(1, 10) for b in range(1, 10)]
half = [[q for q in qs if (q[0] + q[1] * 2) % 4 // 2 == k] for k in (0, 1)]
def run(s, fmt, **k): return L.run([fmt.format(a, b) for a, b in s], **k)
T, S = "What is {}+{}?", "What is {} + {}?"
first = lambda s: torch.tensor([L.index[str(a + b)[0]] for a, b in s], device=L.dev)
def right(t, s): return round(float((t.logits[:, -1].argmax(-1) == first(s)).float().mean()), 3)
Q = -2  # the "?" sits just before <sep> in both
s = half[0]; hold = {}
def grab(site, l, x):
    if site == "mlp" and l == LAYER:
        hold["x"] = x.detach().requires_grad_(); return hold["x"]
t = run(s, T, edit=grab, grad=True); lp = t.logits[:, -1].log_softmax(-1)
good, bad = first(s), torch.tensor([L.index[str(b)] for a, b in s], device=L.dev)
(lp.gather(1, good[:, None]) - lp.gather(1, bad[:, None])).sum().backward()
diff = run(s, S).mlp[LAYER][:, Q] - hold["x"].detach()[:, Q]
est = (hold["x"].grad[:, Q] * diff).mean(0); rank = est.argsort(descending=True)
g = half[1]; src = run(g, S).mlp[LAYER][:, Q]
def copy(idx):
    def e(site, l, x):
        if site == "mlp" and l == LAYER:
            x = x.clone(); x[:, Q, idx] = src[:, idx]; return x
    return right(run(g, T, edit=e), g)
R = {"sums": len(g), "tight": right(run(g, T), g), "spaced": right(run(g, S), g), "all layer 3 neurons": copy(torch.arange(2048, device=L.dev))}
for k in (1, 2, 5, 10, 20, 50, 100, 200): R[f"top {k}"] = copy(rank[:k])
rnd = torch.Generator().manual_seed(0); R["200 at random"] = copy(torch.randperm(2048, generator=rnd)[:200].to(L.dev))
R["single"] = sorted(((int(i), copy(rank[j:j + 1])) for j, i in enumerate(rank[:20])), key=lambda x: -x[1])
a, b = run(g, T).mlp[LAYER][:, Q].mean(0), src.mean(0)
R["top neurons"] = [dict(index=int(i), tight=round(float(a[i]), 2), spaced=round(float(b[i]), 2), label=N[int(i)]["label"]) for i in rank[:12]]
(OUT / "neuron_question_mark.json").write_text(json.dumps(R, indent=1))
for k, v in R.items(): print(k, v)

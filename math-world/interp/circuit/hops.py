"""Which heads move the first number: 4 -> the space (read at space 1), and the space -> end mark.
Swap one head's output for its output in a sum with another first number; see how far the answer follows."""
import json
from carry_lib import *
P = [(a, b) for a in range(1, 10) for b in range(1, 10)]; Q = [((a + 3) % 9 + 1, b) for a, b in P]
def swap(hs, at):
    s = 0
    for sg in "+-":
        S, c = build("{a} {s} {b}", P, sg), C[sg]
        def p(k, l, v):
            if k == "z" and any(L == l for L, _ in hs):
                v = v.clone()
                for L, h in hs:
                    if L == l: v[:, at, h] = c["z"][l][:, at, h]
            return v
        s += answered(S, [val(*q, sg) for q in Q], p)/2
    return round(s, 3)
C = {sg: run(net, build("{a} {s} {b}", Q, sg), keep=True)[1] for sg in "+-"}
rows = []
for name, at in (("space 1", 5), ("end mark", 9)):
    r = {f"{l}.{h}": swap([(l, h)], at) for l in range(5) for h in range(8)}
    r.update({f"all heads, layer {l}": swap([(l, h) for h in range(8)], at) for l in range(5)})
    if at == 9: r["2.2+3.3"] = swap([(2, 2), (3, 3)], at)
    rows.append(dict(at=name, follows=r)); print(name, "answer follows:", sorted(r.items(), key=lambda x: -x[1])[:8])
A = {}
for name, f, K in (("4 + 3", "{a} {s} {b}", P), ("4+3", "{a}{s}{b}", P), ("15+3", "{a}{s}{b}", [(a, b) for a in range(11, 100, 4) for b in range(1, 10)]), ("15 + 3", "{a} {s} {b}", [(a, b) for a in range(11, 100, 4) for b in range(1, 10)])):
    S = build(f, K, "+"); c = run(net, S, keep=True)[1]; pcs = [PIECES[i] for i in S[0].tolist()]
    for q, i in (("space 1", 5 if name == "4 + 3" else 6 if name == "15 + 3" else None), ("end mark", S.shape[1]-2)):
        if i is None: continue
        for h in ((2,2),(3,3),(3,7),(1,4)) if q == "end mark" else [(l, k) for l in range(3) for k in range(8)]:
            w = c["att"][h[0]][:, h[1], i].mean(0).tolist(); A[f"{name} {q} {h[0]}.{h[1]}"] = [round(x, 3) for x in w]
            if q == "end mark": print(f"{name:7} {q} head {h[0]}.{h[1]}", "  ".join(f"[{n}]{p} {x:.2f}" for n, (p, x) in enumerate(zip(pcs, w)) if x > .04))
            elif sum(w[4:i]) > .5: print(f"{name:7} space 1 head {h[0]}.{h[1]} on the first number: {sum(w[4:i]):.2f}")
(OUT/"hops.json").write_text(json.dumps(dict(swaps=rows, attention=A), indent=1))

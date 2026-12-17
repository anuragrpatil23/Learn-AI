"""Is it the space piece, or the distance it makes? And do the few heads act together?"""
import json, sys
from patching import *
rows = []
def go(label, to, patchf=None, **kw):
    o = []
    for g in groups:
        D, S = g[to], g[1-to]; k = {a: f(D) for a, f in kw.items()}
        r, d = verdict(run(net, D["seq"], patchf(D, S) if patchf else None, **k)[0], D["seq"], D["n"], D["ok"])
        o.append((int(r.sum()), int(d.sum()), len(g["P"])))
    r, d = sum(x[0] for x in o)/fails, sum(x[1] for x in o)/fails
    rows.append(dict(test=label, start="4+3" if to == 0 else "4 + 3", right=round(r, 3), dropped=round(d, 3), right_by_group={g["name"]: round(x[0]/x[2], 3) for g, x in zip(groups, o)}))
    print(f"{rows[-1]['start']:6} {label:66} right {r:.2f}  0+second {d:.2f}  {list(rows[-1]['right_by_group'].values())}")
def gap(before, after):
    def f(D):
        s = D["pos"]["sign"][0]; T = D["seq"].shape[1]
        return [i + (before if i >= s else 0) + (after if i > s else 0) for i in range(T)]
    return f
def close(which):           # spaces stay as pieces but take up no room
    def f(D):
        s = D["pos"]["sign"][0]; T = D["seq"].shape[1]
        return [i - (1 if 1 in which and i >= s-0 else 0) - (1 if 2 in which and i >= s+2 else 0) for i in range(T)]
    return f
for g in () if sys.argv[1] != "a" else ((0,0),(1,0),(0,1),(1,1),(2,0),(3,0)): go(f"gap of {g[0]} before the sign, {g[1]} after; no piece added", 0, places=gap(*g))
for w in () if sys.argv[1] != "a" else ((1,),(2,),(1,2)): go(f"space {w} kept as a piece, its gap closed", 1, places=close(w))
role = lambda D, r: range(D["pos"]["first"][0], D["seq"].shape[1]) if r == "anyone" else D["pos"][r]
PART = sys.argv[1]
for q in ("sign", "second", "end mark", "sep", "anyone") if PART == "a" else ():
    for w, off in (("space 1", -1), ("space 2", 1)):
        go(f"{q} may not look at {w}", 1, block=lambda D: [(a, D["pos"]["sign"][0]+off) for a in role(D, q)])
# heads together, at the end mark
def heads(hs, kind="z"):
    def mk(D, S):
        def p(k, l, v):
            if k != kind: return v
            v = v.clone(); e, es = D["pos"]["end mark"][0], S["pos"]["end mark"][0]
            for L_, h in hs:
                if L_ != l: continue
                if kind == "z": v[:, e, h] = S["c"]["z"][l][:, es, h]
                else:
                    row = S["c"]["att"][l][:, h, es]; new = torch.zeros_like(v[:, h, e])
                    for r in ("prefix", "first", "sign", "second", "end mark"):
                        for pd, ps in zip(D["pos"][r], S["pos"][r]): new[:, pd] = row[:, ps]
                    v[:, h, e] = new / new.sum(-1, keepdim=True)
            return v
        return p
    return mk
sets = {"2.2": [(2,2)], "3.3": [(3,3)], "2.2+3.3": [(2,2),(3,3)], "1.4+2.2+3.3": [(1,4),(2,2),(3,3)], "1.4+2.2+3.3+3.7": [(1,4),(2,2),(3,3),(3,7)],
        "all heads layers 1-3": [(l,h) for l in (1,2,3) for h in range(8)]}
sets["layers 1-3 without those four"] = [x for x in sets["all heads layers 1-3"] if x not in sets["1.4+2.2+3.3+3.7"]]
for n, hs in sets.items() if PART == "b" else ():
    go(f"end mark, output of {n}", 0, heads(hs)); go(f"end mark, output of {n}", 1, heads(hs))
    go(f"end mark, only where {n} looks", 0, heads(hs, "att")) ; go(f"end mark, only where {n} looks", 1, heads(hs, "att"))
(OUT/f"causes_{PART}.json").write_text(json.dumps(rows, indent=1))

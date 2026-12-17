"""Copy activations between "4 + 3" and "4+3", matched by the job of the piece (first number, sign, ...).
fix: spaced run -> tight run, share of pairs whose answer becomes right.
break: tight run -> spaced run, share whose answer becomes 0 (sign) second."""
import json
from common import *
net = get_model()
ROLES = ["prefix", "first", "sign", "second", "end mark", "sep"]
WR = {"What is": ("What is ", "?"), "Calculate": ("Calculate ", ".")}

def batch(pre, post, sg, P, spaced):
    """Questions with the right answer, then with the dropped answer, padded after <end>."""
    g = " " if spaced else ""
    qs = [ids(f"{pre}{a}{g}{sg}{g}{b}{post}") for a, b in P]
    n, np_ = len(qs[0]), len(ids(pre)) - 1
    pos = dict(prefix=list(range(np_)), first=[np_], sign=[np_+1+spaced], second=[np_+2+2*spaced])
    pos["end mark"], pos["sep"] = [n-2], [n-1]
    ans = []
    for which in (0, 1):
        for a, b in P:
            v = ((a+b if sg == "+" else a-b) if which == 0 else (b if sg == "+" else -b))
            ans.append([INDEX[ch] for ch in str(v)] + [END])
    L = max(map(len, ans))
    seq = torch.tensor([q + a + [END]*(L-len(a)) for q, a in zip(qs*2, ans)], device=DEV)
    ok = torch.tensor([[i < len(a) for i in range(L)] for a in ans], device=DEV)
    return seq, pos, n, ok

def verdict(logits, seq, n, ok):
    hit = ((logits[:, n-1:-1].argmax(-1) == seq[:, n:]) | ~ok).all(1)
    h = len(hit)//2
    return hit[:h], hit[h:]          # gives the right answer, gives the dropped answer

groups = []
tot = fails = 0
for w, (pre, post) in WR.items():
    for sg in "+-":
        P = [(a, b) for a in range(1, 10) for b in range(1, 10) if not (sg == "-" and a == b and False)]
        with torch.no_grad():
            r = {}
            for sp in (1, 0):
                s, pos, n, ok = batch(pre, post, sg, P, sp); r[sp] = verdict(run(net, s)[0], s, n, ok)
        keep = (r[1][0] & r[0][1]).tolist(); tot += len(P)
        P = [p for p, k in zip(P, keep) if k]; fails += len(P)
        g = {"name": f"{w} {sg}", "P": P}
        for sp in (1, 0):
            s, pos, n, ok = batch(pre, post, sg, P, sp)
            with torch.no_grad(): _, c = run(net, s, keep=True)
            g[sp] = dict(seq=s, pos=pos, n=n, ok=ok, c=c)
        groups.append(g)
print(f"{fails} of {tot} pairs: right with spaces, 0+second without")

def score(specs, to):
    """specs: list of (kind, layer, head or None, role). to=0 fixes the tight run; to=1 breaks the spaced one."""
    won = {}
    for g in groups:
        D, S = g[to], g[1-to]
        def patch(k, l, v):
            for kk, ll, h, role in specs:
                if kk == k and ll == l:
                    v = v.clone()
                    for pd, ps in zip(D["pos"][role], S["pos"][role]):
                        src = S["c"][k][l]
                        if h is None: v[:, pd] = src[:, ps]
                        else: v[:, pd, h] = src[:, ps, h]
            return v
        right, drop = verdict(run(net, D["seq"], patch)[0], D["seq"], D["n"], D["ok"])
        won[g["name"]] = (int((right if to == 0 else drop).sum()), len(g["P"]), int((right | drop).sum()))
    return sum(v[0] for v in won.values())/fails, {k: round(v[0]/v[1], 3) for k, v in won.items()}

if __name__ == "__main__":
    rows = []
    def add(label, specs):
        f, fg = score(specs, 0); b, bg = score(specs, 1)
        rows.append(dict(patch=label, fix=round(f, 3), brk=round(b, 3), fix_by_group=fg, break_by_group=bg)); return f, b
    L = net.c.n_layer
    for kind, name in (("resid", "everything entering layer"), ("attn_out", "attention of layer"), ("mlp", "neurons of layer")):
        print(f"\n{name}: fix / break, by position\n{'':6}" + "".join(f"{r:>14}" for r in ROLES + ["all"]))
        for l in range(L + (kind == "resid")):
            line = f"{l:<6}"
            for role in ROLES + ["all"]:
                f, b = add(f"{kind} {l} {role}", [(kind, l, None, r) for r in (ROLES if role == "all" else [role])])
                line += f"{f:>8.2f}/{b:<5.2f}"
            print(line)
    heads = []
    for l in range(L):
        for h in range(8):
            for role in ROLES[1:] + ["all"]:
                f, b = add(f"head {l}.{h} {role}", [("z", l, h, r) for r in (ROLES if role == "all" else [role])])
                heads.append((f, b, l, h, role))
    print("\nheads, best at fixing"); [print(f"{f:.2f} fix {b:.2f} break  head {l}.{h} at {r}") for f, b, l, h, r in sorted(heads, reverse=True)[:14]]
    print("\nheads, best at breaking"); [print(f"{f:.2f} fix {b:.2f} break  head {l}.{h} at {r}") for f, b, l, h, r in sorted(heads, key=lambda x: -x[1])[:14]]
    (OUT / "patching.json").write_text(json.dumps(dict(pairs=fails, of=tot, rows=rows), indent=1))

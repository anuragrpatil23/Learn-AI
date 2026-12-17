"""Where the end mark (and <sep>) looks, head by head, in the four spacings."""
import json
from common import *
net = get_model(); SH = []
forms = {"4 + 3": " {} ", "4+3": "{}", "4 +3": " {}", "4+ 3": "{} "}
P = [(a, b) for a in range(1, 10) for b in range(1, 10)]
res = {}
for f, t in forms.items():
    acc = {}
    for sg in "+-":
        qs = [ids(f"What is {a}{t.format(sg)}{b}?") for a, b in P]
        names = ["What", "sp", "is", "sp0", "first"] + (["space1"] if t[0] == " " else []) + ["sign"] + (["space2"] if t[-1] == " " else []) + ["second", "end mark", "sep"]
        _, c = run(net, torch.tensor(qs, device=DEV), keep=True)
        for l in range(10):
            A = c["att"][l].mean(0).cpu()
            for q in ("sign", "second", "end mark", "sep"):
                for h in range(8):
                    acc.setdefault(f"{l}.{h} {q}", []).append(dict(zip(names, A[h, names.index(q)].tolist())))
    res[f] = {k: {n: round(sum(d[n] for d in v)/len(v), 3) for n in v[0]} for k, v in acc.items()}
(OUT/"attention.json").write_text(json.dumps(res, indent=1))
def line(k):
    for f in forms: print(f"  {k:14}{f:6}", "  ".join(f"{n} {w:.2f}" for n, w in res[f][k].items() if w >= .03))
for k in ("1.4 end mark", "2.2 end mark", "3.3 end mark", "3.7 end mark", "5.7 sep", "6.2 sep", "7.1 sep"): line(k); print()
d = sorted(((res["4 + 3"][k]["first"] - res["4+3"][k]["first"]), k) for k in res["4+3"])
print("looks at first number more with spaces:", [(k, round(x, 2), res["4 + 3"][k]["first"], res["4+3"][k]["first"]) for x, k in d[::-1][:14]])
print("looks at first number more without:", [(k, round(x, 2)) for x, k in d[:8]])

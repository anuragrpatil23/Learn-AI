"""How often each way of writing the sum gives the right answer, the answer to 0 (sign) second, or something else."""
import collections, json, random
from common import *
random.seed(0)
net = get_model()
# the written-out pass must match the model
s = torch.tensor([ids("What is 4+3?")], device=DEV)
print("written-out pass, largest score difference:", float((run(net, s)[0] - net(s)).abs().max()))
FORMS = {"spaces": "{a} {s} {b}", "none": "{a}{s}{b}", "left only": "{a} {s}{b}", "right only": "{a}{s} {b}"}
WRAP = {"What is": "What is {}?", "Calculate": "Calculate {}.", "bare": "{}"}
def nums(d): return list(range(1, 10)) if d == 1 else random.sample(range(10**(d-1), 10**d), 30)
res = []
for wname, w in WRAP.items():
    for da, db in ((1,1),(1,2),(2,1),(2,2),(3,1),(1,3)):
        for sg in "+-":
            P = [(a, b) for a in nums(da) for b in nums(db)]
            P = P if len(P) <= 300 else random.sample(P, 300)
            for f, t in FORMS.items():
                ans = greedy(net, [w.format(t.format(a=a, s=sg, b=b)) for a, b in P])
                c = collections.Counter()
                oth = collections.Counter()
                for (a, b), y in zip(P, ans):
                    right, drop = (a+b, b) if sg == "+" else (a-b, -b)
                    k = "right" if y == str(right) else "0+second" if y == str(drop) else "other"
                    c[k] += 1
                    if k == "other": oth[f"{a}{sg}{b}->{y}"] += 1
                n = len(P)
                res.append(dict(wrap=wname, da=da, db=db, sign=sg, form=f, n=n, **{k: round(c[k]/n, 3) for k in ("right","0+second","other")}, examples=list(oth)[:6]))
                r = res[-1]; print(f"{wname:10} {da}x{db} {sg} {f:10} n={n:3} right {r['right']:.2f} drop {r['0+second']:.2f} other {r['other']:.2f}", r["examples"][:4])
(OUT / "behaviour.json").write_text(json.dumps(res, indent=1))

"""Other ways of writing the tight sum, to see what brings the first number back."""
import collections, json
from common import *
net = get_model(); P = [(a, b) for a in range(1, 10) for b in range(1, 10)]; rows = []
for t in ("What is {a}{s}{b}?", "What is {a}{s}{b}", "{a}{s}{b}?", "{a}{s}{b}", "Calculate {a}{s}{b}", "What is 0{a}{s}{b}?", "What is 1{a}{s}{b}?", "What is {a}.0{s}{b}?", "What is -{a}{s}{b}?", "What is ({a}){s}{b}?", "What is ({a}{s}{b})?", "What is  {a}{s}{b}?", "What is {a}  {s}{b}?", "What is {s}{b}?", "What is 0 {s} {b}?"):
    for sg in "+-":
        if "{a}" not in t:
            y = greedy(net, [t.format(s=sg, b=b) for b in range(1, 10)]); r = dict(form=t, sign=sg, answers=y)
        else:
            y = greedy(net, [t.format(a=a, s=sg, b=b) for a, b in P]); c = collections.Counter()
            for (a, b), v in zip(P, y):
                a = -a if " -{a}" in t else a + 10 if " 1{a}" in t else a
                c["right" if v == str(a+b if sg == "+" else a-b) else "dropped" if v == str(b if sg == "+" else -b) else "other"] += 1
            r = dict(form=t, sign=sg, **{k: round(c[k]/81, 3) for k in ("right", "dropped", "other")}, examples=y[27:31])
        rows.append(r); print(r)
(OUT/"variants.json").write_text(json.dumps(rows, indent=1))

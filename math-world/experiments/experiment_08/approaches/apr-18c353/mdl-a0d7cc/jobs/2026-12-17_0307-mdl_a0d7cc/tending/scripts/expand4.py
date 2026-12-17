"""How many training expand questions have two factors that each keep two or more terms once collected."""
import os, re
from collections import Counter
from pools import training_rows
DATA = os.environ["DATA"]


def collected(t):
    """Terms left in a bracket of plain sums; None if it holds anything else."""
    c = Counter()
    for s in re.findall(r"[+-]?[^+-]+", t.replace(" ", "")):
        m = re.fullmatch(r"([+-]?)(?:(\d+)\*?)?(?:([a-z])(?:\*\*(\d+))?)?", s)
        if not m or not (m[2] or m[3]): return None
        c[int(m[4] or 1) if m[3] else 0] += (-1 if m[1] == "-" else 1) * int(m[2] or 1)
    return sum(v != 0 for v in c.values())


rows = list(training_rows(DATA, "polynomials__expand", 40_000, 3))
n = Counter(); shown = []
for q, a in rows:
    m = re.fullmatch(r"Expand \(([^()]*)\)\*\(([^()]*)\)\.", q)
    if not m: n["other shape"] += 1; continue
    k = [collected(t) for t in m.groups()]
    if None in k: n["not read"] += 1; continue
    n["both keep two or more" if min(k) > 1 else "one collapses"] += 1
    if min(k) > 1: shown.append((q, a))
from look import at
L, t = at(os.environ["RUN"], 360000), __import__("time").time()
right = wrong = first = 0
for q, a in shown[:100]:
    if __import__("time").time() - t > 60: break
    g = L.generate(q); g = g if isinstance(g, str) else g[0]; ok = g.strip() == a
    right += ok; wrong += not ok; first += (not ok) and " " not in g.strip()
    if right + wrong <= 8: print(q, "->", a, "| model:", g)
print("both keep two or more: right", right, "wrong", wrong, "of them a single term", first)

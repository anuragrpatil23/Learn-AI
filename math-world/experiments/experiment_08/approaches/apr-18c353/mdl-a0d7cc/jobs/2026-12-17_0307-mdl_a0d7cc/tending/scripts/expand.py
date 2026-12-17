"""How the generator writes short expand and add questions, and what the model writes for the plain ones, in different dress."""
import os, re, sys
from pools import training_rows
from look import at
RUN, DATA = os.environ["RUN"], os.environ["DATA"]
for k in ("polynomials__expand", "polynomials__add", "polynomials__collect"):
    rows = sorted(training_rows(DATA, k, 40_000, 3), key=lambda q: len(q[0])); print("##", k, [len(q) for q, _ in rows[::8000]])
    for q, a in rows[:6] + rows[4000:4006]: print("  ", q, "->", a)
    if k.endswith("expand"): print("  two brackets with one letter each:", sum(bool(re.fullmatch(r"Expand \(-?(\d+\*)?([a-z]) [+-] \d+\)\*\(-?(\d+\*)?\2 [+-] \d+\)\.", q)) for q, _ in rows), "of", len(rows))
L = at(RUN, 360000)
for q in ("Expand (x + 2)*(x + 3).", "Expand (2*x + 2)*(x + 3).", "Expand (-3*x - 1)*(-x - 4).", "Expand (3*x - 1)*(2*x - 4 + 1).", "Expand (3*x - 1)*(2*x**2 - 4).", "Expand (0*x + 3*x - 1)*(2*x - 4).", "What is (x + 2)*(x + 3)?", "Collect the terms in 3*x + 2 + 5*x + 4.", "Let f(x) = 3*x + 2. Let g(x) = 5*x + 4. What is f(x) + g(x)?"):
    print(q, "->", L.generate(q), "| as expand:", L.generate(q, kind="polynomials__expand"))

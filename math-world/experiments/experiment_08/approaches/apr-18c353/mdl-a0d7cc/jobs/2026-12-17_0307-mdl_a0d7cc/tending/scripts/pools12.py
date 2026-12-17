"""Multiplying out brackets that don't collapse, comparing small fractions, small numbers between bases, two equations with small
numbers. Kept out: a bracket squared, (x + 3)**2."""
import os, random, time
from fractions import Fraction as F
from pools import save, solved, longest_numbers, encode
RUN, DATA, KEYS = (os.environ[k] for k in ("RUN", "DATA", "KEYS"))
t0, longest, r = time.time(), longest_numbers(DATA), random.Random(12)


def multiplied_out(text):
    """A polynomial in one letter, multiplied out and collected, highest power first, as DeepMind writes it."""
    import re
    letters = set(re.findall(r"[a-z]", text))
    if len(letters) != 1 or not re.fullmatch(r"[a-z\d+\-*() ]+", text):
        raise ValueError(text)

    class P:
        def __init__(self, c): self.c = {p: v for p, v in c.items() if v}
        def of(o): return o if isinstance(o, P) else P({0: o})
        def __add__(s, o): o = P.of(o); return P({p: s.c.get(p, 0) + o.c.get(p, 0) for p in {*s.c, *o.c}})
        def __mul__(s, o):
            o, out = P.of(o), {}
            for p, v in s.c.items():
                for q, w in o.c.items(): out[p + q] = out.get(p + q, 0) + v * w
            return P(out)
        def __neg__(s): return s * -1
        def __sub__(s, o): return s + P.of(o) * -1
        def __rsub__(s, o): return P.of(o) + s * -1
        def __pow__(s, n): return s if n == 1 else s * s ** (n - 1)
        __radd__, __rmul__ = __add__, __mul__
    x = letters.pop()
    c = P.of(eval(text, {"__builtins__": {}}, {x: P({1: 1})})).c
    out = ""
    for p in sorted(c, reverse=True):
        v = c[p]; a = abs(v)
        body = str(a) if p == 0 else ("" if a == 1 else f"{a}*") + (x if p == 1 else f"{x}**{p}")
        out += ("-" if v < 0 else "") + body if not out else (" - " if v < 0 else " + ") + body
    return out or "0"


def bigger_or_smaller(asked):
    """asked: (bigger or smaller, first, second)."""
    from fractions import Fraction
    word, a, b = asked
    v = sorted((Fraction(a), Fraction(b)))
    return v[1] if word == "bigger" else v[0]


def change_base(asked):
    """asked: (digits, from base, to base)."""
    text, a, b = asked
    n, s = int(text, a), ""
    while n:
        s, n = "0123456789abcdef"[n % b] + s, n // b
    return s or "0"


def two_equations(asked):
    """asked: (a, b, c, d, e, f, which) for a*x + b*y = c, d*x + e*y = f. Cramer's rule."""
    a, b, c, d, e, f, which = asked
    det = a * e - b * d
    v = (c * e - b * f, a * f - c * d)[which]
    if det == 0 or v % det:
        raise ValueError(asked)
    return v // det


def put(name, qs, kind, solve, why):
    n = save(RUN, name, solved(qs, kind, solve), KEYS, why, longest); print(name, n["questions"], n["dropped"], n["examples"][:7], round(time.time() - t0), flush=True)


term = lambda c, x, p=1: (f"{c}*" if abs(c) != 1 else "-" if c < 0 else "") + (x if p == 1 else f"{x}**{p}")
signed = lambda t: f"- {t[1:]}" if t[0] == "-" else f"+ {t}"
nz = lambda t: r.choice([v for v in range(-t, t + 1) if v])
L = "abcdfghjklmnopqrstuvwxyz"


def bracket(x, big=12):
    k = r.random(); a, b = term(nz(r.choice((1, 3, 9))), x), str(nz(big))
    if k < .75: return f"({a} {signed(b)})"
    if k < .88: return f"({b} {signed(a)})"
    return f"({term(nz(5), x, 2)} {signed(a if r.random() < .5 else b)})"


qs = []
while len(qs) < 380_000:
    x, k = r.choice(L), r.random()
    if k < .55: t = f"{bracket(x)}*{bracket(x)}"; q = r.choice(("Expand {}.", "Expand {}.", "What is {}?", "Calculate {}.")) if False else "Expand {}."
    elif k < .7: t = f"{r.randint(2, 12)}*{bracket(x)}"; q = "Expand {}."
    elif k < .78: t = f"{term(nz(9), x)}*{bracket(x)}"; q = "Expand {}."
    elif k < .9: t = f"{r.randint(2, 9)}*{bracket(x)} {r.choice('+-')} {r.randint(2, 9)}*{bracket(x)}"; q = r.choice(("Expand {}.", "Collect the terms in {}."))
    else: t = f"{bracket(x)} {r.choice('+-')} {bracket(x)}"; q = r.choice(("Collect the terms in {}.", "Expand {}."))
    qs.append((q.format(t), t))
put("brackets", qs, "polynomials__expand", multiplied_out, "brackets multiplied out and collected, where nothing cancels")
qs = []
while len(qs) < 200_000:
    one = lambda: str(F(nz(r.choice((9, 20))), r.randint(1, 15)))
    a, b, w = one(), one() if r.random() < .8 else str(r.randint(-3, 3)), r.choice(("bigger", "smaller"))
    if F(a) != F(b): qs.append((f"Which is {w}: {a} or {b}?", (w, a, b)))
put("fractions_pair", qs, "comparison__pair", bigger_or_smaller, "comparing small fractions")
qs = []
while len(qs) < 200_000:
    a, b = r.sample(range(2, 17), 2); a, b = (a, 10) if r.random() < .3 else (10, b) if r.random() < .45 else (a, b); n = r.randint(2, r.choice((60, 300, 1000)))
    if a == b: continue
    s = change_base((str(n), 10, a))
    qs.append((r.choice((f"What is {s} (base {a}) in base {b}?", f"Convert {s} (base {a}) to base {b}.")), (s, a, b)))
put("bases", qs, "numbers__base_conversion", change_base, "numbers up to 1000 between bases")
qs = []
while len(qs) < 250_000:
    x, y = r.sample(L, 2); a, b, d, e, u, v = nz(6), nz(6), nz(6), nz(6), r.randint(-9, 9), r.randint(-9, 9)
    if a * e == b * d: continue
    c, f, w = a * u + b * v, d * u + e * v, r.randint(0, 1); line = lambda p, q: f"{term(p, x)} {signed(term(q, y))}"
    qs.append((f"Solve {line(a, b)} = {c}, {line(d, e)} = {f} for {(x, y)[w]}.", (a, b, c, d, e, f, w)))
put("two_equations", qs, "algebra__linear_2d", two_equations, "two equations with small whole numbers")

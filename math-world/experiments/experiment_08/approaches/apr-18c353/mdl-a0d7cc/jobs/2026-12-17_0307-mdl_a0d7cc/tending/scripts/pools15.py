"""Three brackets multiplied, and a bracket cubed. Same multiplier as scripts/pools12."""
import os, random, time
from pools import save, solved, longest_numbers
RUN, DATA, KEYS = (os.environ[k] for k in ("RUN", "DATA", "KEYS"))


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


r, qs, nz = random.Random(15), [], lambda t: r.choice([v for v in range(-t, t + 1) if v])


def bracket(x):
    a, b = nz(r.choice((1, 1, 3))), nz(r.choice((3, 6)))
    return f"({'-' if a < 0 else ''}{'' if abs(a) == 1 else f'{abs(a)}*'}{x} {'+' if b > 0 else '-'} {abs(b)})"


for _ in range(200_000):
    x, z = r.choice("abcdfghjklmnopqrstuvwxyz"), r.random(); p = bracket(x)
    t = f"{p}**3" if z < .25 else f"{p}*{bracket(x)}*{bracket(x)}" if z < .65 else f"{p}**2*{bracket(x)}" if z < .75 else f"{x}*{p}*{bracket(x)}" if z < .9 else f"{r.randint(2, 5)}*{p}*{bracket(x)}"
    qs.append((f"Expand {t}.", t))
assert multiplied_out("(x + 2)**3") == "x**3 + 6*x**2 + 12*x + 8" and multiplied_out("(x + 1)*(x + 2)*(x + 3)") == "x**3 + 6*x**2 + 11*x + 6"
n = save(RUN, "three_brackets", solved(qs, "polynomials__expand", multiplied_out), KEYS, "three brackets multiplied, and a bracket cubed", longest_numbers(DATA))
print(n["questions"], n["dropped"], n["examples"][:8])

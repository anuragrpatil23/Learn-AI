"""Fifth fixed set, from snapshot 12 on: the smallest plain cases of the kinds outside arithmetic. Answers are worked out by code."""
import random, time
from collections import Counter
from fractions import Fraction as F
from itertools import permutations
from fresh import check

N = 50


def poly(c, x):  # c: numbers from the highest power down, written as DeepMind writes them
    out, top = "", len(c) - 1
    for i, v in enumerate(c):
        p = top - i
        if v == 0: continue
        body = (str(abs(v)) if p == 0 or abs(v) != 1 else "") + ("*" if p and abs(v) != 1 else "") + ("" if p == 0 else x if p == 1 else f"{x}**{p}")
        out += (("-" if v < 0 else "") if not out else (" - " if v < 0 else " + ")) + body
    return out or "0"


def based(n, b):
    s = ""
    while n: s = "0123456789abcdef"[n % b] + s; n //= b
    return s or "0"


def cases():
    out, r = [], random.Random(55555)
    add = lambda label, q, a: out.append((q, str(a), "small: " + label))
    nz = lambda t: r.choice([v for v in range(-t, t + 1) if v])
    for i in range(N):
        x, a, b, c, d = r.choice("xyzwkt"), nz(5), nz(9), nz(5), nz(9)
        add("expand two brackets", f"Expand ({poly([a, b], x)})*({poly([c, d], x)}).", poly([a * c, a * d + b * c, b * d], x))
        add("expand a bracket squared", f"Expand ({poly([a, b], x)})**2.", poly([a * a, 2 * a * b, b * b], x))
        add("collect", f"Collect the terms in {poly([a, 0], x)} {'+' if c > 0 else '-'} {poly([abs(c), 0], x)} + {abs(d)}.", poly([a + c, abs(d)], x)) if a + c else None
        add("derivative", f"Differentiate {poly([a, b, d], x)} with respect to {x}.", poly([2 * a, b], x))
        add("nth term", f"What is the k'th term of {', '.join(str(b + a * j) for j in range(1, 5))}?", poly([a, b], "k"))
        p, q = sorted(r.sample(range(-9, 10), 2))
        add("roots", f"What is {x} in {poly([1, -p - q, p * q], x)} = 0?", f"{p}, {q}")
        n, e, f = r.randint(5, 99), r.randint(2, 12), r.choice((2, 3, 4, 8, 16))
        add("to another base", f"What is {n} (base 10) in base {f}?", based(n, f))
        add("from another base", f"What is {based(n, f)} (base {f}) in base 10?", n)
        pr = [k for k in range(2, n + 1) if n % k == 0 and all(k % j for j in range(2, k))]
        add("prime factors", f"List the prime factors of {n}.", ", ".join(map(str, pr)))
        add("is it prime", f"Is {n} a prime number?", pr == [n])
        u, v = r.randint(1, 6), r.randint(0, 59); m = r.randint(5, 290); t = u * 60 + v + m
        add("minutes later", f"What is {m} minutes after {u}:{v:02d} AM?", f"{(t // 60 - 1) % 12 + 1}:{t % 60:02d} {'AM' if t < 720 else 'PM'}")
        add("minutes between", f"How many minutes are there between {u}:{v:02d} AM and {(t // 60 - 1) % 12 + 1}:{t % 60:02d} {'AM' if t < 720 else 'PM'}?", m)
        g, h = r.randint(1, 5), r.randint(1, 5); s = r.choice(("ab", "aa", "bb")); w = Counter(permutations("a" * g + "b" * h, 2)) if g + h > 1 else {}
        tot = (g + h) * (g + h - 1); ways = g * h if s == "ab" else g * (g - 1) if s == "aa" else h * (h - 1)
        add("pick two letters", f"Two letters picked without replacement from {{a: {g}, b: {h}}}. What is prob of sequence {s}?", F(ways, tot))
        add("larger fraction", f"Which is bigger: {F(abs(a), abs(b) + 1)} or {F(abs(c), abs(d) + 1)}?", (lambda y, z: None if y == z else y if y > z else z)(F(abs(a), abs(b) + 1), F(abs(c), abs(d) + 1)))
        add("root of a product", f"Simplify sqrt({e * e * f}).", None)
        add("two unknowns", f"Solve {poly([a, 0], 'x')} + y = {a * p + q}, x - y = {p - q} for x.", p) if a != -1 else None
        add("power rule", f"Simplify {x}**{e}*{x}**{abs(b)} assuming {x} is positive.", f"{x}**{e + abs(b)}")
    return [o for o in out if o[1] != "None"]


def judge5(run, step, keys):
    t = time.time(); check(run, step, cases(), keys, show=2); print(f"{time.time() - t:.0f} s")

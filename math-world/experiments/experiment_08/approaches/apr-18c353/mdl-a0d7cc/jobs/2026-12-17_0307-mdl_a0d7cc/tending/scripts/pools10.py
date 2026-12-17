"""Fractions, squares and cubes, equations with brackets, small sequences, units. Kept out of each: c - a/b; a letter squared less
a number; k*(x + a) = c; Let x, then a sequence ending in + x; hours to minutes."""
import os, random, time
from pools import save, solved, longest_numbers, encode
RUN, DATA, KEYS = (os.environ[k] for k in ("RUN", "DATA", "KEYS"))
t0, longest, r = time.time(), longest_numbers(DATA), random.Random(10)
tight = lambda t: t if r.random() < .8 else t.replace(" ", "")
ask = lambda t: r.choice(("What is {}?", "What is {}?", "Calculate {}.", "Evaluate {}.", "{}")).format(tight(t))


def fractions(text):
    import re
    from fractions import Fraction
    if not re.fullmatch(r"[\d+\-*/() ]+", text):
        raise ValueError(text)
    return eval(re.sub(r"\d+", lambda m: f"Fraction({m.group()})", text), {"Fraction": Fraction, "__builtins__": {}})


def with_powers(asked):
    """asked: ([(letter, number), ...], the sum asked for), ** up to 3."""
    import re
    lets, last = asked
    if not re.fullmatch(r"[a-z\d+\-*() ]+", last) or re.search(r"\*\*(?![23](?!\d))", last):
        raise ValueError(last)
    return eval(last, {"__builtins__": {}}, dict(lets))


def solve_linear(asked):
    """asked: (letter, left side, right side), each straight in the letter. The value that makes them equal."""
    import re
    from fractions import Fraction
    x, left, right = asked
    for s in (left, right):
        if not re.fullmatch(r"[a-z\d+\-*() ]+", s):
            raise ValueError(s)
    gap = lambda v: Fraction(eval(left, {"__builtins__": {}}, {x: v}) - eval(right, {"__builtins__": {}}, {x: v}))
    slope = gap(1) - gap(0)
    v = -gap(0) / slope
    if gap(v) != 0 or v.denominator != 1:
        raise ValueError(asked)
    return v.numerator


def next_term(terms):
    """The next term when the first or the second differences stay the same."""
    d = [b - a for a, b in zip(terms, terms[1:])]
    dd = [b - a for a, b in zip(d, d[1:])]
    if len(dd) < 2 and len(set(d)) > 1 or len(set(dd)) > 1:
        raise ValueError(terms)
    return terms[-1] + d[-1] + dd[-1]


def convert(asked):
    """asked: (amount, size of the unit given, size of the unit wanted), as text. An exact decimal."""
    from fractions import Fraction
    amount, a, b = map(Fraction, asked)
    v = amount * a / b
    s = f"{v.numerator * 10 ** 9 // v.denominator:010d}"
    if Fraction(int(s), 10 ** 9) != v:
        raise ValueError(asked)
    return (s[:-9] + "." + s[-9:]).rstrip("0").rstrip(".")


def put(name, qs, kind, solve, why, most):
    qs = [q for q in qs if encode(q[0], "", kind)[1] <= most]
    n = save(RUN, name, solved(qs, kind, solve), KEYS, why, longest); print(name, n["questions"], n["dropped"], n["examples"][:7], round(time.time() - t0), flush=True)


frac = lambda: f"{r.randint(1, r.choice((5, 9, 20)))}/{r.randint(2, r.choice((6, 9, 12, 15)))}"
qs = []
while len(qs) < 600_000:
    k, op = r.random(), r.choice("+-")
    if k < .5: t = f"{frac()} {op} {frac()}"
    elif k < .62: t = r.choice((f"{frac()} {op} {r.randint(1, 20)}", f"{r.randint(1, 20)} + {frac()}"))
    elif k < .78: t = f"{frac()} {op} {frac()} {r.choice('+-')} {frac()}"
    elif k < .88: t = f"{frac()} * {frac()}"
    else: t = f"{r.randint(2, 12)}*({frac()} {op} {frac()})"
    if k < .5 or fractions(t).denominator <= 2000: qs.append((ask(t), t))
put("fractions", qs, "arithmetic__mixed", fractions, "sums and products of small fractions", 67)
qs = []
while len(qs) < 350_000:
    k, n, m, c, d = r.random(), r.randint(1, 25), r.randint(1, 12), r.randint(1, 60), r.randint(2, 9); op = r.choice("+-"); x, y = r.sample("abcdfghjklmnopqrstuvwxyz", 2)
    if k < .5: t = r.choice((f"{n}**2 {op} {c}", f"{c} {op} {n}**2", f"{m}**3 {op} {c}", f"{n}**2 {op} {m}**2", f"{d}*{n}**2", f"{d}*{m}**2 {op} {c}", f"({n} {op} {m})**2", f"{n}**2", f"{m}**3")); qs.append((ask(t), ([], t)))
    else:
        t = r.choice((f"{x}**2 + {c}", f"{c} {op} {x}**2", f"{d}*{x}**2", f"{x}**2 {op} {y}", f"{x}**2 {op} {d}*{x}", f"{x}**3", f"{d}*{x}**2 {op} {c}", f"{x}**2"))
        qs.append((" ".join(f"Let {a} = {v}." for a, v in ((x, m if "3" == t[-1] else n), (y, c)) if a in t) + f" What is {tight(t)}?", ([(x, m if "3" == t[-1] else n), (y, c)], t)))
put("powers", qs, "polynomials__evaluate", with_powers, "squares and cubes of small numbers, also through letters", 64)
qs = []
while len(qs) < 450_000:
    x = r.choice("abcdfghjklmnopqrstuvwxyz"); v, k, m, a, b = r.randint(-15, 15), r.randint(2, 12), r.randint(1, 9), r.randint(1, 20), r.randint(1, 20)
    i = r.random(); sg = lambda n: f"+ {n}" if n >= 0 else f"- {-n}"
    if i < .3: left, right = r.choice(((f"{k}*({x} - {a})", str(k * (v - a))), (str(k * (a + v)), f"{k}*({a} + {x})"), (f"{k}*({a} - {x})", str(k * (a - v))), (str(k * (v - a)), f"{k}*({x} - {a})")))
    elif i < .5: left, right = f"{k}*({x} {r.choice('+-')} {a}) {r.choice('+-')} {b}", None
    elif i < .7: left, right = f"{k}*({x} {r.choice('+-')} {a})", f"{m}*{x}"
    elif i < .85: left, right = f"{k}*{x} {r.choice('+-')} {a} {r.choice('+-')} {m}*{x}", None
    else: left, right = f"{k}*({m}*{x} {r.choice('+-')} {a})", None
    if right is None: right = str(eval(left, {}, {x: v}))
    elif right == f"{m}*{x}": right += " " + sg(eval(left, {}, {x: v}) - m * v)
    try: solve_linear((x, left, right))
    except (ValueError, ZeroDivisionError): continue
    if r.random() < .3 and i >= .3: left, right = right, left
    qs.append((f"Solve {left} = {right} for {x}.", (x, left, right)))
put("equations", qs, "algebra__linear_1d", solve_linear, "equations with one letter and brackets", 46)
qs = []
while len(qs) < 250_000:
    s, d, e, n = r.randint(-20, 60), r.randint(-12, 15), r.choice((0, 0, 1, 2, 3, -1)), r.choice((4, 4, 5)); terms = [s + d * j + e * j * (j - 1) // 2 * (1 if e % 2 == 0 or True else 1) for j in range(n)]
    shown = [str(t) for t in terms]
    if r.random() < .5: j = r.randrange(n); b = r.randint(1, 20); shown[j] = f"{terms[j] - b} + {b}" if r.random() < .5 else f"{terms[j] + b} - {b}"
    qs.append((r.choice(("What is next in {}?", "What comes next: {}?", "What is the next term in {}?")).format(", ".join(shown)), terms))
put("sequences", qs, "algebra__sequence_next_term", next_term, "short sequences with small steps, some terms written as sums", 123)
U = [dict(weeks=604800, days=86400, hours=3600, minutes=60, seconds=1), dict(kilometers="1000", meters="1", centimeters="1/100", millimeters="1/1000"),
     dict(tonnes="1000000", kilograms="1000", grams="1", milligrams="1/1000"), dict(litres="1", millilitres="1/1000"), dict(centuries=100, decades=10, years=1)]
qs = []
while len(qs) < 250_000:
    u = r.choice(U); a, b = r.sample(list(u), 2)
    if (a, b) == ("hours", "minutes"): continue
    from fractions import Fraction as F
    ratio = F(u[a]) / F(u[b]); n = r.randint(1, 60)
    if ratio < 1: n = n * int(1 / ratio) if (1 / ratio) % 10 or r.random() < .5 else n
    n = str(n) if r.random() < .8 or ratio < 1 else f"{n}.{r.choice('25')}"
    if len(n) > 7: continue
    shown = f"{int(n) - 3} + 3" if n.isdigit() and 3 < int(n) < 100 and r.random() < .3 else n
    if shown == n: q = r.choice((f"How many {b} are there in {n} {a}?", f"What is {n} {a} in {b}?", f"Convert {n} {a} to {b}."))
    else: q = f"Let x = {shown}. How many {b} are there in x {a}?"
    try: convert((n, str(u[a]), str(u[b])))
    except ValueError: continue
    qs.append((q, (n, str(u[a]), str(u[b]))))
put("units", qs, "measurement__conversion", convert, "small amounts in other units", 46)

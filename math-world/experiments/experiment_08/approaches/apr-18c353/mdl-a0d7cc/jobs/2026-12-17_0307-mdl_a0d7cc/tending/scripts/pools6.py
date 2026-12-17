"""Small programs (functions and letters, the lines in any order), longer sums, numbers in words, chains of decimals.
Kept out: g(f(a)), f(a) + f(b), f(a + b), words with 'plus', and sums of exactly 12 digits."""
import os, random, re, time
from fractions import Fraction
from pools import save, solved, longest_numbers
RUN, DATA, KEYS = (os.environ[k] for k in ("RUN", "DATA", "KEYS"))
t0, longest, r = time.time(), longest_numbers(DATA), random.Random(6)
show = lambda n, t: print(t, n["questions"], n["dropped"], n["examples"][:5], round(time.time() - t0), flush=True)


def run_program(asked):
    """asked: ([(letter or function, its argument's letter or "", expression), ...] in any order, the expression asked for)."""
    import re
    lines, last = asked
    known, left = {"__builtins__": {}}, list(lines)
    if any(not re.fullmatch(r"[a-z\d+\-*() ]+", e) for _, _, e in left + [("", "", last)]):
        raise ValueError(asked)
    while left:
        ready = [x for x in left if set(re.findall(r"[a-z]", x[2])) - {x[1]} <= set(known)]
        if not ready:
            raise ValueError(asked)
        for name, arg, e in ready:
            known[name] = eval(f"lambda {arg}: {e}" if arg else e, known)
            left.remove((name, arg, e))
    return eval(last, known)


def exact_decimal(text):
    import re
    from fractions import Fraction
    total = Fraction(0)
    for sign, n in re.findall(r"([+-]?)\s*(-?\d+(?:\.\d+)?)", text):
        total += Fraction(n) * (-1 if sign == "-" else 1)
    s = f"{abs(total.numerator) * 10 ** 6 // total.denominator:07d}"
    if Fraction(int(s), 10 ** 6) != abs(total):
        raise ValueError(text)
    s = (s[:-6] + "." + s[-6:]).rstrip("0").rstrip(".")
    return ("-" if total < 0 else "") + s


def words_to_number(text):
    """The value of a sum whose numbers may be written in words."""
    names = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty").split()
    tens = {"thirty": 30, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
    a, op, b = text.split("|")
    v = [int(x) if x.lstrip("-").isdigit() else tens[x] if x in tens else names.index(x) for x in (a, b)]
    return v[0] - v[1] if op == "minus" else v[0] * v[1] if op == "times" else v[0] + v[1]


num = lambda top=20: r.randint(0, 12) if r.random() < .6 else r.randint(1, top)
coef = lambda: r.randint(2, 9)
spaced = lambda e: e if r.random() < .8 else e.replace(" ", "")
qs = []
while len(qs) < 1_100_000:
    names = r.sample("abcdfghjklmnopqrstuvwxyz", 7); f, g, x, y, u, v, z = names
    body = lambda a: r.choice((f"{coef()}*{a} {r.choice('+-')} {num()}", f"{num()} - {coef()}*{a}", f"{a} {r.choice('+-')} {num()}", f"{coef()}*({a} {r.choice('+-')} {num()})"))
    lines, k = [(f, x, body(x))], r.random()
    if r.random() < .35: lines.append((g, y, body(y)))
    if k < .25: last = f"{f}({num()}) {r.choice('+-')} {num()}"
    elif k < .35: last = f"{coef()}*{f}({num()})"
    elif k < .45: last = f"{num()} {r.choice('+-')} {f}({num()})"
    elif k < .62: lines.append((u, "", f"{num()} {r.choice('+-*')} {num()}")); last = r.choice((f"{f}({u})", f"{f}({u}) {r.choice('+-')} {num()}", f"{f}({u}) {r.choice('+-')} {u}"))
    elif k < .8: lines.append((z, "", f"{f}({num()})")); last = r.choice((f"{z} {r.choice('+-')} {num()}", f"{coef()}*{z}", z))
    else:  # letters only, each in terms of the next, so order matters
        lines = [(u, "", f"{r.choice((v, f'{coef()}*{v}'))} {r.choice('+-')} {num()}"), (v, "", r.choice((str(num()), f"{num()} {r.choice('+-')} {num()}")))]
        if r.random() < .4: lines.append((z, "", f"{u} {r.choice('+-')} {r.choice((v, str(num())))}"))
        last = r.choice((lines[-1][0] if len(lines) > 2 else u, f"{u} {r.choice('+-')} {v}", f"{u} {r.choice('+-')} {num()}"))
    r.shuffle(lines)
    if abs(run_program((lines, last))) > 5000: continue
    q = " ".join(f"Let {n}({a}) = {spaced(e)}." if a else f"Let {n} = {spaced(e)}." for n, a, e in lines)
    qs.append((f"{q} {r.choice(('What is {}?', 'What is {}?', 'Calculate {}.', 'Give {}.', 'Determine {}.')).format(spaced(last))}", (lines, last)))
show(save(RUN, "programs", solved(qs, "polynomials__evaluate", run_program), KEYS, "functions and letters, lines in any order", longest), "programs")
qs = []
while len(qs) < 500_000:
    d = r.choice((5, 6, 7, 8, 9, 10, 11, 13, 14)); e = d if r.random() < .7 else r.randint(3, d); 
    if e == 12: continue
    t = f"{r.randint(10 ** (d - 1), 10 ** d - 1)} {r.choice('+-')} {r.randint(10 ** (e - 1), 10 ** e - 1)}"
    if r.random() < .3: t += f" {r.choice('+-')} {r.randint(10 ** (e - 1), 10 ** e - 1)}"
    qs.append((r.choice(("What is {}?", "Calculate {}.", "{}")).format(spaced(t)), t))
show(save(RUN, "longer_add", solved(qs, "arithmetic__add_or_sub", exact_decimal), KEYS, "two or three whole numbers of up to 14 digits, none of 12", longest), "longer_add")
W = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty fifty sixty seventy eighty ninety".split()
qs = []
while len(qs) < 250_000:
    a, b = (r.choice(W) if r.random() < .7 else str(r.randint(0, 999)) for _ in range(2))
    if a.isdigit() and b.isdigit(): continue
    op = r.choice(("minus", "times", "and")); form = {"minus": "What is {} minus {}?", "times": "What is {} times {}?", "and": "Add {} and {}."}[op]
    qs.append((form.format(a, b), f"{a}|{op}|{b}"))
show(save(RUN, "words", solved(qs, "arithmetic__add_or_sub", words_to_number), KEYS, "numbers written in words", longest), "words")
qs = []
while len(qs) < 600_000:
    one = lambda: (lambda p: f"{r.randint(0, 99 if r.random() < .7 else 999)}" + (f".{r.randint(1, 10 ** p - 1):0{p}d}".rstrip("0") if p else ""))(r.choice((0, 1, 1, 2, 2, 3)))
    t = one() + "".join(f" {r.choice('+-')} {one()}" for _ in range(r.choice((1, 2, 2, 3))))
    qs.append((r.choice(("What is {}?", "What is {}?", "Calculate {}.", "{}")).format(spaced(t)), t))
show(save(RUN, "decimals", solved(qs, "arithmetic__add_or_sub", exact_decimal), KEYS, "chains of 2 to 4 decimals", longest), "decimals")

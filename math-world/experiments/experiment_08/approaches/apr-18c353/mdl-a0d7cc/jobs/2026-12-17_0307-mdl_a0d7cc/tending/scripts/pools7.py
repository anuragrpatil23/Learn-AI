"""Joins in every shape at once, across 17 kinds: a whole number of the generator's question replaced by any small expression equal
to it, in place or behind a letter. Nothing longer than the kind's longest training question. Also: fetching two or three values.
Kept out: remainder, multiples, comparing a pair, f(a) + f(b), g(f(a)). New in practice: rounding, the common divisor, solving for
one letter, and a sum written inside f( )."""
import json, os, pathlib, random, re, time
import numpy as np
from pools import save, solved, training_rows, longest_numbers, encode
RUN, DATA, KEYS = (os.environ[k] for k in ("RUN", "DATA", "KEYS"))
t0, longest, r = time.time(), longest_numbers(DATA), random.Random(77)
D = pathlib.Path(DATA) / "train"
kinds, kind_, sep = json.loads((D / "kinds.json").read_text()), np.load(D / "kind.npy", mmap_mode="r"), np.load(D / "sep.npy", mmap_mode="r")
limit = np.zeros(len(kinds), int)
for at in range(0, len(sep), 4_000_000): np.maximum.at(limit, np.asarray(kind_[at:at + 4_000_000]).astype(int), np.asarray(sep[at:at + 4_000_000]).astype(int))
WHOLE = re.compile(r"(?<![\w.^/*:\-])\d{1,4}(?![\w.*/:]*[\w*/:])(?!\.\d)")


def same_question(made):
    """made: (text with {0}, {1} where the numbers were, the expressions, the generator's question, its answer)."""
    import re
    text, sums, question, answer = made
    for i, s in enumerate(sums):
        if not re.fullmatch(r"[\d+\-*() ]+", s):
            raise ValueError(s)
        text = text.replace("{%d}" % i, str(eval(s, {"__builtins__": {}})))
    if text != question:
        raise ValueError(question)
    return answer


def worked(asked):
    """asked: ([(letter, number), ...], the sum asked for)."""
    import re
    lets, last = asked
    if not re.fullmatch(r"[a-z\d+\-* ]+", last):
        raise ValueError(last)
    return eval(last, {"__builtins__": {}}, dict(lets))


def express(n):
    k = r.random()
    if k < .3 and n > 1: x = r.randint(1, n - 1); return f"{x} + {n - x}"
    if k < .5: y = r.randint(1, max(9, min(n, 99))); return f"{n + y} - {y}"
    if k < .68:
        p = [d for d in range(2, 13) if n % d == 0 and n // d > 1]
        if p: d = r.choice(p); return r.choice((f"{d}*{n // d}", f"{n // d} * {d}"))
    if k < .85 and n > 4:
        d, m = r.randint(2, 9), r.randint(2, max(2, min(40, n // 2))); z = n - d * m
        if z: return f"{d}*{m} {'+' if z > 0 else '-'} {abs(z)}"
    a, b = r.randint(1, max(2, n)), r.randint(1, 30); z = n - a - b
    return f"{a} + {b} {'+' if z >= 0 else '-'} {abs(z)}"


KINDS = "arithmetic__mul arithmetic__div arithmetic__add_or_sub arithmetic__nearest_integer_root algebra__sequence_next_term algebra__linear_2d algebra__linear_1d comparison__sort comparison__kth_biggest comparison__closest numbers__lcm numbers__gcd numbers__is_prime numbers__list_prime_factors numbers__place_value numbers__round_number polynomials__evaluate".split()
for kind in KINDS:
    qs, most, long = [], limit[kinds.index(kind)], 0
    for q, a in training_rows(DATA, kind, 240_000, 9):
        spots = [m for m in WHOLE.finditer(q) if 2 <= int(m[0]) <= 2000]
        if kind == "polynomials__evaluate": spots = [m for m in spots if q[m.start() - 1] == "("]
        if not spots or "{" in q: continue
        spots = sorted(r.sample(spots, min(len(spots), r.choice((1, 1, 1, 2)))), key=lambda m: m.start())
        free = [c for c in "abcdfghjklmnopqrstuvwxyz" if not re.search(rf"(?<![A-Za-z]){c}(?![A-Za-z])", q)]
        sums, blank, new, lets, at = [express(int(m[0])) for m in spots], "", "", "", 0
        for i, (m, s) in enumerate(zip(spots, sums)):
            blank += q[at:m.start()] + "{%d}" % i; new += q[at:m.start()]; at = m.end()
            if r.random() < .25: s = s.replace(" ", "")
            if kind != "polynomials__evaluate" and r.random() < .45 and len(free) > 2:
                c = free.pop(r.randrange(len(free))); lets += f"Let {c} = {s}. "; new += c
            else:
                before, after = q[:m.start()].rstrip()[-1:], q[m.end():].lstrip()[:1]
                inside = kind == "polynomials__evaluate"
                operator = not inside and (kind.startswith("arithmetic") or (before and before in "+-*/(") or (after and after in "+-*/)"))
                new += f"({s})" if operator or (not inside and r.random() < .3) else s
        new = lets + new + q[at:]
        if encode(new, "", kind)[1] > most: long += 1; continue
        n = re.findall(r"\d+(?:\.\d+)?", new)
        if kind.startswith("arithmetic") and sum(len(x.replace(".", "")) for x in n) > 20: long += 1; continue
        qs.append((new, (blank + q[at:], sums, q, a)))
    name = "wide_" + kind.split("__")[1]
    try: note = save(RUN, name, solved(qs, kind, same_question), KEYS, "one or two numbers replaced by any small expression equal to them; the generator's answer", longest)
    except SystemExit as e: print(name, "NOT MADE", e, flush=True); continue
    print(name, note["questions"], "too long:", long, note["dropped"], note["examples"][:3], round(time.time() - t0), flush=True)
qs = []
while len(qs) < 500_000:
    n = r.choice((2, 2, 2, 3)); ls = r.sample("abcdfghjklmnopqrstuvwxyz", n)
    lets = [(c, r.randint(1, r.choice((20, 99, 99, 999)))) for c in ls]; o = r.sample(ls, n)
    last = o[0] + "".join(f" {r.choice('+-')} {c}" for c in o[1:]) if r.random() < .9 else f"{r.randint(2, 9)}*{o[0]} {r.choice('+-')} {o[1]}"
    qs.append((" ".join(f"{r.choice(('Let', 'Let', 'Suppose'))} {c} = {v}." for c, v in lets) + " " + r.choice(("What is {}?", "What is {}?", "Calculate {}.")).format(last if r.random() < .8 else last.replace(" ", "")), (lets, last)))
n = save(RUN, "fetch", solved(qs, "polynomials__evaluate", worked), KEYS, "two or three values fetched at once", longest)
print("fetch", n["questions"], n["dropped"], n["examples"][:3], round(time.time() - t0), flush=True)

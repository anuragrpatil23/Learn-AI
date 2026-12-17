"""Functions inside functions and several calls in one sum; several numbers of a list each replaced by a sum; three or four longer
numbers. Within the size limits. Kept out: f(f(a)), three functions deep, z - x where z = x*y, remainder, multiples, comparing a pair."""
import json, os, random, re, time
from pools import save, solved, training_rows, longest_numbers, encode
RUN, DATA, KEYS = (os.environ[k] for k in ("RUN", "DATA", "KEYS"))
t0, longest, r = time.time(), longest_numbers(DATA), random.Random(8)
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



def same_question(made):
    """made: (text with {0}, {1}, ... where the numbers were, the sums, the generator's question, its answer)."""
    import re
    text, sums, question, answer = made
    for i, s in enumerate(sums):
        if not re.fullmatch(r"[\d+\-*() ]+", s):
            raise ValueError(s)
        text = text.replace("{%d}" % i, str(eval(s, {"__builtins__": {}})))
    if text != question:
        raise ValueError(question)
    return answer


def exact(text):
    import re
    if not re.fullmatch(r"[\d+\- ]+", text):
        raise ValueError(text)
    return eval(text, {"__builtins__": {}})


WHOLE, qs = re.compile(r"(?<![\w.^/*:])-?\d{1,3}(?![\w.*/:]*[\w*/:])(?!\.\d)"), []
LIMIT = {"comparison__sort": 39, "comparison__kth_biggest": 88, "comparison__closest": 80, "numbers__lcm": 44}


def summed(n):
    if n < 0 or r.random() < .35: b = r.randint(1, 30); a = n + b; return f"{a} - {b}" if a >= 0 else f"-{-a} - {b}"
    a = r.randint(0, n); return f"{a} + {n - a}"


for kind, most in LIMIT.items():
    qs = []
    for q, a in training_rows(DATA, kind, 330_000, 11):
        spots = list(WHOLE.finditer(q))
        if len(spots) < 2 or "{" in q: continue
        spots = sorted(r.sample(spots, r.randint(2, min(4, len(spots)))), key=lambda m: m.start())
        sums, blank, new, at = [summed(int(m[0])) for m in spots], "", "", 0
        for i, (m, s) in enumerate(zip(spots, sums)):
            blank += q[at:m.start()] + "{%d}" % i; new += q[at:m.start()] + s; at = m.end()
        new += q[at:]
        if encode(new, "", kind)[1] <= most: qs.append((new, (blank + q[at:], sums, q, a)))
    show(save(RUN, "many_" + kind.split("__")[1], solved(qs, kind, same_question), KEYS, "two to four numbers of the question each replaced by a sum", longest), kind)
qs = []
while len(qs) < 500_000:
    ds = [r.randint(2, 6) for _ in range(r.choice((3, 3, 4)))]
    if sum(ds) > 20: continue
    t = "".join((f" {r.choice('+-')} " if i else "") + str(r.randint(10 ** (d - 1), 10 ** d - 1)) for i, d in enumerate(ds))
    qs.append((r.choice(("What is {}?", "What is {}?", "Calculate {}.", "{}")).format(t if r.random() < .75 else t.replace(" ", "")), t))
show(save(RUN, "threes", solved(qs, "arithmetic__add_sub_multiple", exact), KEYS, "three or four numbers of 2 to 6 digits, at most 20 digits in all", longest), "threes")
num, coef = lambda: r.randint(0, 20), lambda: r.randint(2, 9)
qs = []
while len(qs) < 900_000:
    f, g, x, y, u, z = r.sample("abcdfghjklmnopqrstuvwxyz", 6)
    body = lambda a: r.choice((f"{coef()}*{a} {r.choice('+-')} {num()}", f"{num()} - {coef()}*{a}", f"{a} {r.choice('+-')} {num()}", f"{coef()}*{a}"))
    lines, k = [(f, x, body(x)), (g, y, body(y))], r.random()
    if k < .35: last = f"{g}({f}({num()}))"
    elif k < .5: lines.pop(); last = f"{f}({num()}) {r.choice('+-')} {f}({num()})"
    elif k < .65: last = f"{f}({num()}) {r.choice('+-')} {g}({num()})"
    elif k < .75: last = f"{g}({f}({num()})) {r.choice('+-')} {num()}"
    elif k < .87: lines.append((u, "", r.choice((str(num()), f"{num()} {r.choice('+-')} {num()}")))); last = f"{g}({f}({u}))"
    else: lines.append((u, "", f"{f}({num()})")); last = r.choice((f"{g}({u})", f"{u} {r.choice('+-')} {f}({num()})", f"{g}({u}) {r.choice('+-')} {u}"))
    r.shuffle(lines)
    if abs(run_program((lines, last))) > 3000: continue
    q = " ".join(f"Let {n}({a}) = {e}." if a else f"Let {n} = {e}." for n, a, e in lines) + " " + r.choice(("What is {}?", "What is {}?", "Calculate {}.", "Give {}.", "Determine {}.")).format(last)
    if encode(q, "", "polynomials__evaluate")[1] <= 64: qs.append((q, (lines, last)))
show(save(RUN, "nested", solved(qs, "polynomials__evaluate", run_program), KEYS, "one function inside another, and several calls in one sum", longest), "nested")

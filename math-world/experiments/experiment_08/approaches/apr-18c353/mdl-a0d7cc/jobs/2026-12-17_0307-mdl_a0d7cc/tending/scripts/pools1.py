"""Three pools: small sums with + - * and brackets; sums through letters; two-number sums in other spacings.
Held out on purpose, to see whether the two skills join up: letters with *, common factor of a sum, whole sums in brackets."""
import os, random, re, sys, time
from pools import save, solved, respace, longest_numbers
RUN, DATA, KEYS = (os.environ[k] for k in ("RUN", "DATA", "KEYS"))
t0, longest = time.time(), longest_numbers(DATA)


def exact(text):
    import re
    if not re.fullmatch(r"[\d+\-*() ]+", text):
        raise ValueError(text)
    return eval(text, {"__builtins__": {}})


def through_letters(asked):
    """asked: ([(letter, sum), ...], the sum asked for). Each letter is worked out in turn from the ones before it."""
    import re
    known, (lets, last) = {}, asked
    for letter, text in [*lets, ("", last)]:
        if not re.fullmatch(r"[a-z\d+\- ]+", text):
            raise ValueError(text)
        known[letter] = eval(text, {"__builtins__": {}}, dict(known))
    return known[""]


r = random.Random(1)


def number():
    k = r.random()
    return r.randint(0, 12) if k < .45 else r.randint(1, 99) if k < .9 else -r.randint(1, 40)


def tree(n):  # returns (text, strength of its outermost operator)
    if n == 1:
        return str(number()), 9
    k = r.randint(1, n - 1)
    (a, pa), (b, pb), op = tree(k), tree(n - k), r.choice("+-+-*")
    p = 2 if op == "*" else 1
    if pa < p or (pa < 9 and r.random() < .15): a = f"({a})"
    if pb < p or (pb == p and op == "-") or (pb < 9 and r.random() < .3): b = f"({b})"
    return f"{a} {op} {b}", p


def spacing(t):
    k = r.random()
    if k < .55: return t
    if k < .75: return t.replace(" ", "")
    return re.sub(" ", lambda m: r.choice(["", " "]), t)


ASK = ["What is {}?"] * 3 + ["Calculate {}.", "Evaluate {}.", "{}", "What is the value of {}?", "Work out {}."]
qs = []
while len(qs) < 1_200_000:
    t = tree(r.choice((2, 2, 3, 3, 3, 4, 4, 5)))[0]
    if abs(exact(t)) <= 9999:
        qs.append((r.choice(ASK).format(spacing(t)), t))
print(save(RUN, "small_steps", solved(qs, "arithmetic__mixed", exact), KEYS, "small sums with + - * and brackets: the order of the steps", longest), round(time.time() - t0), flush=True)

LETTERS, qs = [c for c in "abcdfghjklmnopqrstuvwxyz"], []
while len(qs) < 1_200_000:
    ls = r.sample(LETTERS, 3); lets = []
    for i in range(r.choice((1, 2, 2, 3))):
        atoms = lambda: r.choice(ls[:i]) if i and r.random() < .6 else str(abs(number()))
        lets.append((ls[i], atoms() if r.random() < .3 else f"{atoms()} {r.choice('+-')} {atoms()}"))
    n = len(lets)
    last = ls[n - 1] if r.random() < .5 else f"{ls[n - 1]} {r.choice('+-')} {r.choice(ls[:n - 1]) if n > 1 and r.random() < .6 else abs(number())}"
    q = " ".join(f"{r.choice(('Let', 'Let', 'Suppose'))} {c} = {spacing(t)}." for c, t in lets)
    qs.append((q + " " + r.choice(("What is {}?", "What is {}?", "Calculate {}.", "Give {}.", "What is the value of {}?")).format(spacing(last)), (lets, last)))
print(save(RUN, "letters", solved(qs, "polynomials__evaluate", through_letters), KEYS, "letters standing for numbers, one to three in a row, + and - only", longest), round(time.time() - t0), flush=True)

change = lambda q: re.sub(r"(?<=[\d)]) ?([+\-]) ?(?=[\d(-])", lambda m: r.choice(["", " "]) + m[1] + r.choice(["", " "]), q)
print(save(RUN, "spacing_sums", respace(DATA, "arithmetic__add_or_sub", change, 1_500_000, seed=3), KEYS, "two-number sums in every spacing", longest), round(time.time() - t0), flush=True)

"""The tender's fixed questions, the same at every snapshot: does a rule hold when the case looks different?
Numbers are random, answers are worked out exactly by code. Labels in one family share their sums, so they compare."""
import json, random, re, sys, time
from fractions import Fraction
from math import gcd
from fresh import check, random_sums, worked_out

N = 60
sp = lambda t, s=" {} ": re.sub(r"(?<=[\d)])[+\-*/]", lambda m: s.format(m.group()), t)  # an operator, not a minus sign


def ev(t):  # like worked_out, and it takes negative numbers
    return str(eval(re.sub(r"\d+", lambda m: f"Fraction({m.group()})", t), {"Fraction": Fraction, "__builtins__": {}}))


def nested(r, n):  # n numbers, + and -, brackets placed at random
    if n == 1:
        return str(r.randint(1, 30))
    k = r.randint(1, n - 1)
    a, b = nested(r, k), nested(r, n - k)
    return f"{a}{r.choice('+-')}{'(' + b + ')' if n - k > 1 else b}"


def cases():
    out, r = [], random.Random(20261217)
    add = lambda label, q, a, g=None: out.append((q, str(a), label) + ((f"{label.split(':')[0]}{g}",) if g is not None else ()))
    # how many numbers, all of one or two digits; training text stops at 7, practice may go to 9
    for n in (2, 3, 4, 5, 6, 8, 11):
        for t, a in random_sums(N, (n, n), (1, 2), "+-", seed=n):
            add(f"chain: {n} numbers", f"What is {sp(t)}?", a)
    for n in (3, 4, 6):
        for _ in range(N):
            t = nested(r, n); add(f"brackets: {n} numbers", f"What is {sp(t)}?", ev(t))
    for d in (3, 5, 8):
        for t, a in random_sums(N, (2, 2), (d, d), "+-", seed=100 + d):
            add(f"long numbers: {d} digits", f"What is {sp(t)}?", a)
    for d, e in ((1, 1), (2, 1), (2, 2), (3, 2)):
        for _ in range(N):
            x, y = r.randint(10 ** (d - 1) + 1, 10 ** d - 1), r.randint(10 ** (e - 1) + 1, 10 ** e - 1)
            add(f"times: {d} by {e} digits", f"What is {x} * {y}?", x * y)
    # one set of sums (two numbers, two digits) asked in many ways
    for i, (t, a) in enumerate(random_sums(N, (2, 2), (2, 2), "+-", seed=7)):
        x, op, y = re.fullmatch(r"(\d+)([+-])(\d+)", t).groups()
        s = f"{x} {op} {y}"
        add("ways: What is a + b?", f"What is {s}?", a, i)
        add("ways: tight", f"What is {t}?", a, i)
        add("ways: brackets", f"What is ({s})?", a, i)
        add("ways: a plus b", f"What is {x} {'plus' if op == '+' else 'minus'} {y}?", a, i)
        add("ways: Let x =", f"Let x = {s}. What is x?", a, i)
        add("ways: two letters", f"Let x = {x}. Let y = {y}. What is x {op} y?", a, i)
        add("ways: through a letter", f"Let x = {x}. Calculate x {op} {y}.", a, i)
        add("ways: plus zero", f"What is {s} + 0?", a, i)
        add("ways: as a missing number", f"Solve x {'-' if op == '+' else '+'} {y} = {x} for x.", a, i)
    # two steps, small numbers
    for _ in range(N):
        x, y, z = r.randint(2, 20), r.randint(2, 20), r.randint(2, 9)
        add("steps: sum then sum", f"Let x = {x} + {y}. Let y = x - {z}. What is y?", x + y - z)
        add("steps: sum then times", f"Let x = {x} + {y}. What is {z}*x?", (x + y) * z)
        add("steps: times inside a sum", f"What is {x} + {y} * {z}?", x + y * z)
        add("steps: bracket first", f"What is ({x} + {y}) * {z}?", (x + y) * z)
        add("steps: common factor of a sum", f"What is the greatest common divisor of {x} + {y} and {z * 6}?", gcd(x + y, z * 6))
        k, c = r.randint(2, 9), r.randint(-12, 12)
        add("solve: k*x + b = c", f"Solve {k}*x + {y} = {k * c + y} for x.", c)
        add("solve: x on both sides", f"Solve {k + z}*x + {y} = {z}*x + {k * c + y} for x.", c)
    return out


def judge(run, step, keys):
    t = time.time()
    got = check(run, step, cases(), keys, show=2)
    print(f"all labels, mean {sum(a / b for a, b in got.values()) / len(got):.3f}; {time.time() - t:.0f} s")

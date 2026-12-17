"""Fourth fixed set, from snapshot 10 on: ordinary skills nobody has asked about yet. Answers are worked out by code."""
import random, time
from fractions import Fraction as F
from fresh import check

N = 50


def cases():
    out, r = [], random.Random(31337)
    add = lambda label, q, a: out.append((q, str(a), "new: " + label))
    for i in range(N):
        a, b, c, d, k = r.randint(1, 9), r.randint(2, 9), r.randint(1, 9), r.randint(2, 9), r.randint(2, 9)
        x, y, z = r.randint(-30, 30), r.randint(-30, 30), r.randint(-12, 12)
        add("two fractions", f"What is {a}/{b} + {c}/{d}?", F(a, b) + F(c, d))
        add("fraction times a number", f"What is {a}/{b} * {c}?", F(a, b) * c)
        add("a number and a fraction", f"What is {c} - {a}/{b}?", c - F(a, b))
        add("negative numbers times", f"What is {x} * {z}?", x * z)
        add("square plus a number", f"What is {b + 3}**2 + {c}?", (b + 3) ** 2 + c)
        add("equation with a bracket", f"Solve {k}*(x + {a}) = {k * (z + a)} for x.", z)
        add("equation, x twice", f"Solve x + {b}*x + {a} = {z * (b + 1) + a} for x.", z)
        add("equation, letter on the right", f"Solve {k * z + c} = {c} + {k}*x for x.", z)
        add("greater of two sums", f"Is {x} + {y} greater than {z}?" if x >= 0 and y >= 0 else f"Is {abs(x)} + {abs(y)} greater than {abs(x) + abs(y) + z}?", (x + y > z) if x >= 0 and y >= 0 else z < 0)
        s, t = r.randint(1, 30), r.randint(2, 12)
        add("steady sequence", "What is next in " + ", ".join(str(s + t * j) for j in range(4)) + "?", s + t * 4)
        add("sequence from a letter", f"Let x = {t}. What is next in {s}, {s + t}, {s + 2 * t}, {s + 2 * t} + x?", s + 4 * t)
        add("divides exactly", f"What is {b * d * k} divided by {b}?", d * k)
        add("sum divided", f"What is ({b * d} + {b * k}) / {b}?", d + k)
        add("decimal times a number", f"What is {a}.{b} * {d}?", (lambda v: f"{float(v):.1f}".rstrip("0").rstrip("."))(F(a * 10 + b, 10) * d))
        add("hours to minutes", f"How many minutes are there in {b + 3} hours?", (b + 3) * 60)
        add("hours to minutes, joined", f"Let x = {b} + 3. How many minutes are there in x hours?", (b + 3) * 60)
        add("f with two letters in it", f"Let a = {a}. Let f(x) = a*x + {c}. What is f({d})?", a * d + c)
        add("value of a square", f"Let x = {b}. What is x**2 - {c}?", b * b - c)
        add("four letters", f"Let a = {a}. Let b = {b}. Let c = {c}. Let d = {d}. What is a + b + c + d?", a + b + c + d)
        add("take from", f"Subtract {abs(x)} from {abs(y)}.", abs(y) - abs(x))
    return out


def judge4(run, step, keys):
    t = time.time(); check(run, step, cases(), keys, show=2); print(f"{time.time() - t:.0f} s")

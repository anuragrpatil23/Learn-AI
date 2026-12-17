"""Third fixed set, from snapshot 6 on: further from anything practised. Answers are worked out by code."""
import random, time
from fractions import Fraction as F
from fresh import check, random_sums
from judge import sp

N = 60
WORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()


def dec(x):  # an exact decimal, as DeepMind writes it
    s = f"{float(x):.4f}".rstrip("0").rstrip("."); assert F(s) == x; return "0" if s == "-0" else s


def cases():
    out, r = [], random.Random(4242)
    add = lambda label, q, a: out.append((q, str(a), "far: " + label))
    for t, a in random_sums(N, (2, 2), (12, 12), "+-", seed=1): add("sums of 12 digits", f"What is {sp(t)}?", a)
    for t, a in random_sums(N, (3, 3), (6, 6), "+-", seed=2): add("three numbers of 6 digits", f"What is {sp(t)}?", a)
    for t, a in random_sums(N, (9, 9), (1, 1), "+-", seed=3): add("chain of 9 one-digit numbers", f"What is {sp(t)}?", a)
    prime = lambda n: n > 1 and all(n % d for d in range(2, int(n ** .5) + 1))
    for i in range(N):
        a, b, c, k, m = r.randint(2, 19), r.randint(2, 19), r.randint(2, 19), r.randint(2, 9), r.randint(2, 9)
        add("numbers in words", f"What is {WORDS[a]} plus {WORDS[b]}?", a + b)
        x, y, z = (F(r.randint(1, 999), r.choice((10, 100))) for _ in range(3))
        add("three decimals", f"What is {dec(x)} + {dec(y)} - {dec(z)}?", dec(x + y - z))
        add("f(a) + b", f"Let f(x) = {k}*x + {a}. What is f({b}) + {c}?", k * b + a + c)
        add("f(a) + f(b)", f"Let f(x) = {k}*x + {a}. What is f({b}) + f({c})?", k * b + k * c + 2 * a)
        add("g of f", f"Let f(x) = {k}*x + {a}. Let g(x) = x - {b}. What is g(f({m}))?", k * m + a - b)
        add("two products", f"What is {a}*{k} + {b}*{m}?", a * k + b * m)
        add("two brackets multiplied", f"What is ({a} + {k}) * ({m} + 2)?", (a + k) * (m + 2))
        add("lines in the wrong order", f"Let y = x + {a}. Let x = {b}. What is y?", a + b)
        add("a letter on both sides", f"Let x = {a}. Let y = {b}. Let z = x*y. What is z - x?", a * b - a)
        v = r.randint(10, 80)
        want = i % 2 == 0
        while prime(v + a) != want: v += 1
        add("prime, of a letter's sum", f"Let x = {v}. Is x + {a} prime?", want)
        add("remainder of a product", f"What is the remainder when {a} * {k} is divided by {m}?", a * k % m)
        u = r.sample(range(-20, 40), 3)
        s = [r.randint(1, 15) for _ in u]
        add("sorting three sums", "Sort " + ", ".join(f"{p - q} + {q}" if p - q >= 0 else f"{p + q} - {q}" for p, q in zip(u, s)) + " in ascending order.", ", ".join(map(str, sorted(u))))
    return out


def judge3(run, step, keys):
    t = time.time(); check(run, step, cases(), keys, show=2); print(f"{time.time() - t:.0f} s")

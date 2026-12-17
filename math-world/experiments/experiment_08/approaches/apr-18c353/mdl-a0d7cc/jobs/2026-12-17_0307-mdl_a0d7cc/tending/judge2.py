"""Second fixed set, from snapshot 2 on: joins that no pool practises. Each comes with the same question on the finished
number, so the gap between the two is the cost of joining, not of the second step."""
import random, time
from fresh import check

N = 60


def cases():
    out, r = [], random.Random(777)
    for i in range(N):
        a, b, c = r.randint(5, 60), r.randint(5, 60), r.randint(3, 12)
        s = a + b
        def two(name, joined, plain, ans):
            out.append((joined, str(ans), f"joins: {name}, joined", f"{name}{i}"))
            out.append((plain, str(ans), f"joins: {name}, plain", f"{name}{i}"))
        two("remainder", f"What is the remainder when {a} + {b} is divided by {c}?", f"What is the remainder when {s} is divided by {c}?", s % c)
        if s % 10 != 5:
            two("rounding", f"Round {a} + {b} to the nearest ten.", f"Round {s} to the nearest ten.", (s + 5) // 10 * 10)
        yes = i % 2 == 0
        m = c * r.randint(2, 9) + (0 if yes else r.randint(1, c - 1))
        x = r.randint(1, m - 1)
        two("multiple", f"Is {x} + {m - x} a multiple of {c}?", f"Is {m} a multiple of {c}?", yes)
        lim = s + (r.randint(1, 12) if yes else -r.randint(1, 4))
        two("comparing", f"Let x = {a} + {b}. Is x less than {lim}?", f"Is {s} less than {lim}?", yes)
        k, v = r.randint(2, 9), r.randint(-9, 9)
        two("solving", f"Let x = {a} + {b}. Solve {k}*k + x = {k * v + s} for k.", f"Solve {k}*k + {s} = {k * v + s} for k.", v)
        p, q = r.randint(2, 9), r.randint(1, 12)
        two("function", f"Let f(x) = {p}*x + {q}. What is f({k} + {c})?", f"Let f(x) = {p}*x + {q}. What is f({k + c})?", p * (k + c) + q)
    return out


def judge2(run, step, keys):
    t = time.time(); check(run, step, cases(), keys, show=2); print(f"{time.time() - t:.0f} s")

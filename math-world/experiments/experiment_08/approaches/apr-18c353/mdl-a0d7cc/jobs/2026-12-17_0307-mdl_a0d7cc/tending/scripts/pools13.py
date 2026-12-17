"""A bracket squared; prime factors and primality where the leftover is itself a product; products and sums of square roots.
Kept out: a bracket cubed, three roots multiplied."""
import os, random, time
from pools import save, solved, longest_numbers
RUN, DATA, KEYS = (os.environ[k] for k in ("RUN", "DATA", "KEYS"))
t0, longest, r = time.time(), longest_numbers(DATA), random.Random(13)


def square_out(asked):
    """asked: (a, b, letter, times, plus) for times*(a*x + b)**2 + plus."""
    a, b, x, m, k = asked
    out = ""
    for p, v in ((2, m * a * a), (1, 2 * m * a * b), (0, m * b * b + k)):
        if not v: continue
        body = str(abs(v)) if p == 0 else ("" if abs(v) == 1 else f"{abs(v)}*") + (x if p == 1 else f"{x}**2")
        out += (("-" if v < 0 else "") if not out else (" - " if v < 0 else " + ")) + body
    return out


def prime_factors(n):
    """The different primes that divide n, smallest first, by trial division."""
    out, p = [], 2
    while n > 1:
        if n % p == 0:
            out.append(str(p))
            while n % p == 0: n //= p
        p += 1 if p * p <= n else max(1, n - p)
    return ", ".join(out)


def is_prime(n):
    """Trial division."""
    return n > 1 and all(n % d for d in range(2, int(n ** .5) + 1))


def roots(asked):
    """asked: (sign of the operation or '*', k, a, m, b) for k*sqrt(a) op m*sqrt(b). One term left, or ValueError."""
    op, k, a, m, b = asked

    def out(c, n):
        d = 2
        while d * d <= n:
            while n % (d * d) == 0: c, n = c * d, n // (d * d)
            d += 1
        return c, n
    if op == "*": c, n = out(k * m, a * b)
    else:
        (c, n), (d, q) = out(k, a), out(m, b)
        if n != q: raise ValueError(asked)
        c = c + d if op == "+" else c - d
    if c == 0: return "0"
    return str(c) if n == 1 else ("" if c == 1 else "-" if c == -1 else f"{c}*") + f"sqrt({n})"


def put(name, qs, kind, solve, why):
    n = save(RUN, name, solved(qs, kind, solve), KEYS, why, longest); print(name, n["questions"], n["dropped"], n["examples"][:6], round(time.time() - t0), flush=True)


nz = lambda t: r.choice([v for v in range(-t, t + 1) if v])
L = "abcdfghjklmnopqrstuvwxyz"
assert prime_factors(7105) == "5, 7, 29" and prime_factors(15842) == "2, 89" and prime_factors(13) == "13" and prime_factors(6996) == "2, 3, 11, 53"
assert roots(("*", 1, 2, 1, 6)) == "2*sqrt(3)" and roots(("+", 1, 8, 1, 2)) == "3*sqrt(2)" and square_out((-3, -1, "x", 1, 0)) == "9*x**2 + 6*x + 1"
qs = []
for _ in range(150_000):
    x, a, b = r.choice(L), nz(r.choice((1, 4, 9))), nz(r.choice((5, 12))); m, k = (1, 0) if (z := r.random()) < .6 else (r.randint(2, 6), 0) if z < .8 else (1, nz(9))
    first = ("" if abs(a) == 1 else f"{abs(a)}*") + x; t = f"({'-' if a < 0 else ''}{first} {'+' if b > 0 else '-'} {abs(b)})**2"
    if r.random() < .15: t = f"({b} {'+' if a > 0 else '-'} {first})**2"
    qs.append((f"Expand {f'{m}*' if m > 1 else ''}{t}{'' if not k else f' + {k}' if k > 0 else f' - {-k}'}.", (a, b, x, m, k)))
put("squares", qs, "polynomials__expand", square_out, "a bracket squared")
P = [p for p in range(2, 1000) if is_prime(p)]; mid = [p for p in P if 7 <= p <= 100]
words = ("List the prime factors of {}.", "What are the prime factors of {}?")
ns = {r.choice(mid) * r.choice(mid) * r.choice((1, 1, 2, 3, 4, 5, 6, 10, 12, 15)) for _ in range(60_000)} | {r.choice(mid) * r.choice(mid) * r.choice([p for p in mid if p < 40]) for _ in range(15_000)} | set(range(2, 3000))
ns = [n for n in ns if n < 200_000]; r.shuffle(ns)
put("factors", [(w.format(n), n) for n in ns for w in words], "numbers__list_prime_factors", prime_factors, "prime factors where the leftover is itself a product")
comp = {r.choice(mid) * r.choice([p for p in P if p >= 7]) for _ in range(30_000)}; comp = [n for n in comp if n < 20_000]; prim = [p for p in range(2, 20_000) if is_prime(p)]; r.shuffle(comp)
w = ("Is {} a prime number?", "Is {} composite?")
def prime_or_not(asked):
    """asked: (number, whether the question asks for composite)."""
    n, other = asked
    p = n > 1 and all(n % d for d in range(2, int(n ** .5) + 1))
    return str(p != other)
put("primes", [(w[o].format(n), (n, bool(o))) for n in prim + comp[:len(prim)] for o in (0, 1)], "numbers__is_prime", prime_or_not, "primes against products of two primes with no small divisor")
qs = []
for _ in range(250_000):
    op, k, m = r.choice("**+-"), nz(r.choice((1, 1, 6))), r.choice((1, 1, r.randint(2, 6)))
    if op == "*": a, b = r.randint(2, 40), r.randint(2, 40)
    else: f = r.choice((2, 3, 5, 6, 7, 10, 11, 13)); a, b = f * r.randint(1, 8) ** 2, f * r.randint(1, 8) ** 2
    one = lambda c, n: ("" if c == 1 else "-" if c == -1 else f"{c}*") + f"sqrt({n})"
    if int(a ** .5 + .5) ** 2 == a or int(b ** .5 + .5) ** 2 == b: continue
    qs.append((f"Simplify {one(k, a)}{'*' if op == '*' else f' {op} '}{one(m, b)}.", (op, k, a, m, b)))
put("roots_two", qs, "arithmetic__simplify_surd", roots, "two square roots multiplied, added or subtracted")

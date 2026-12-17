"""Letters picked from a small set, and what the step 420,000 model writes there. Also what it does with a bracket cubed and three roots,
which practice has never shown."""
import os, random, time
from fractions import Fraction
from pools import save, solved, longest_numbers, training_rows
from look import at
RUN, DATA, KEYS = (os.environ[k] for k in ("RUN", "DATA", "KEYS"))
t0, longest, r = time.time(), longest_numbers(DATA), random.Random(14)


def chance(asked):
    """asked: ({letter: how many}, the letters picked in order), without putting any back."""
    from fractions import Fraction
    left, want = asked
    left, p = dict(left), Fraction(1)
    for c in want:
        p *= Fraction(left[c], sum(left.values())); left[c] -= 1
        if p == 0: break
    return p


rows = sorted(training_rows(DATA, "probability__swr_p_sequence", 4000, 3), key=lambda q: len(q[0])); [print(q, "->", a) for q, a in rows[:3] + rows[2000:2004]]
WORD = {2: "Two", 3: "Three", 4: "Four"}
qs, few = [], []
while len(qs) < 120_000:
    ls = r.sample("abcdefghijklmnopqrstuvwxyz", r.randint(2, 4)); left = {c: r.randint(1, 6) for c in ls}; k = r.choice((2, 2, 2, 3, 3, 4))
    if sum(left.values()) < k: continue
    want = "".join(r.choice(ls) for _ in range(k))
    if chance((left, want)) == 0 and r.random() < .7: continue
    s = "{" + ", ".join(f"{c}: {left[c]}" for c in sorted(ls)) + "}" if r.random() < .6 else "".join(r.sample([c for c in ls for _ in range(left[c])], sum(left.values())))
    q = r.choice((f"{WORD[k]} letters picked without replacement from {s}. What is prob of sequence {want}?", f"What is prob of sequence {want} when {WORD[k].lower()} letters picked without replacement from {s}?"))
    qs.append((q, (left, want)))
n = save(RUN, "few_letters", solved(qs, "probability__swr_p_sequence", chance), KEYS, "letters picked from a small set", longest)
print(n["questions"], n["dropped"], n["examples"][:6], round(time.time() - t0), flush=True)
L = at(RUN, 420000); ok = red = 0
for q, a in qs[:60]:
    g, t = L.generate(q), chance(a)
    ok += g == str(t)
    try: red += g != str(t) and Fraction(g) == t
    except Exception: pass
print("few letters, step 420,000:", ok, "of 60 right;", red, "right but not reduced")
for q in ("Expand (x + 2)**3.", "Expand (2*x - 1)**3.", "Expand (x + 1)*(x + 2)*(x + 3).", "Simplify sqrt(2)*sqrt(3)*sqrt(6).", "Simplify sqrt(2)*sqrt(5)*sqrt(10).", "Simplify (sqrt(3) + 1)*(sqrt(3) + 2).", "List the prime factors of 7105.", "List the prime factors of 6996.", "List the prime factors of 15842."): print(q, "->", L.generate(q))

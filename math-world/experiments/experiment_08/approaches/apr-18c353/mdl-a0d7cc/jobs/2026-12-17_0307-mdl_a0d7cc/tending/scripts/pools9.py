"""Sums and differences of two or three products, and letters defined by a product and used again beside their factors.
Kept out: the exact form Let x, Let y, Let z = x*y, z - x."""
import os, random, time
from pools import save, solved, longest_numbers, encode
RUN, DATA, KEYS = (os.environ[k] for k in ("RUN", "DATA", "KEYS"))
t0, longest, r = time.time(), longest_numbers(DATA), random.Random(9)


def through_letters(asked):
    """asked: ([(letter, sum), ...], the sum asked for). Each letter is worked out in turn from the ones before it."""
    import re
    known, (lets, last) = {}, asked
    for letter, text in [*lets, ("", last)]:
        if not re.fullmatch(r"[a-z\d+\-*() ]+", text):
            raise ValueError(text)
        known[letter] = eval(text, {"__builtins__": {}}, dict(known))
    return known[""]


qs = []
while len(qs) < 700_000:
    a, b, c, d = (r.randint(2, r.choice((9, 12, 20, 30))) for _ in range(4)); p = lambda x, y: f"{x}*{y}" if r.random() < .5 else f"{x} * {y}"
    k = r.random()
    if k < .5: t = f"{p(a, b)} {r.choice('+-')} {p(c, d)}"
    elif k < .62: t = f"{p(a, b)} {r.choice('+-')} {p(c, d)} {r.choice('+-')} {r.randint(1, 60)}"
    elif k < .74: t = f"{p(r.randint(2, 9), r.randint(2, 9))} {r.choice('+-')} {p(r.randint(2, 9), r.randint(2, 9))} {r.choice('+-')} {p(r.randint(2, 9), r.randint(2, 9))}"
    else:
        x, y, z = r.sample("abcdfghjklmnopqrstuvwxyz", 3)
        lets, last = r.choice((([(x, str(a)), (y, p(x, b))], f"{y} {r.choice('+-')} {x}"), ([(x, str(a)), (y, str(b))], f"{x}*{y} {r.choice('+-')} {r.choice((x, y, c))}"),
                               ([(x, str(a)), (y, str(b)), (z, f"{x}*{y}")], f"{z} + {r.choice((x, y, c))}"), ([(x, p(a, b)), (y, str(c))], f"{x} {r.choice('+-')} {d}*{y}")))
        qs.append((" ".join(f"Let {n} = {e}." for n, e in lets) + f" What is {last}?", (lets, last))); continue
    qs.append((r.choice(("What is {}?", "What is {}?", "Calculate {}.", "Evaluate {}.", "{}")).format(t if r.random() < .8 else t.replace(" ", "")), ([], t)))
n = save(RUN, "products", solved(qs, "arithmetic__mixed", through_letters), KEYS, "sums of products, in numbers and through letters", longest)
print(n["questions"], n["dropped"], n["examples"], round(time.time() - t0))

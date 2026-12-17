"""Two pools: letters with + - * and up to four lines, some of them not needed; long chains of 5 to 9 small numbers.
Still held out: every form in judge2.py, and the common factor of a sum."""
import os, random, re, time
from pools import save, solved, longest_numbers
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
        if not re.fullmatch(r"[a-z\d+\-*() ]+", text):
            raise ValueError(text)
        known[letter] = eval(text, {"__builtins__": {}}, dict(known))
    return known[""]


r = random.Random(2)
number = lambda: r.randint(0, 12) if r.random() < .55 else r.randint(1, 60)


def spacing(t):
    k = r.random()
    return t if k < .65 else t.replace(" ", "") if k < .85 else re.sub(" ", lambda m: r.choice(["", " "]), t)


def some(letters, want):  # a small sum that uses the letter `want` if given
    a = (want or (r.choice(letters) if letters and r.random() < .5 else str(number())))
    b = r.choice(letters) if letters and r.random() < .35 else str(number())
    k = r.random()
    if k < .12: return a
    if k < .42: return f"{r.randint(2, 12)}*{a}" if not a.isdigit() else f"{a} * {r.randint(2, 12)}"
    if k < .72: return f"{a} {r.choice('+-')} {b}" if r.random() < .5 else f"{b} {r.choice('+-')} {a}"
    if k < .86: return f"{r.randint(2, 9)}*{a} {r.choice('+-')} {b}"
    return f"({a} {r.choice('+-')} {b})*{r.randint(2, 9)}"


LETTERS, qs = "abcdfghjklmnopqrstuvwxyz", []
while len(qs) < 1_600_000:
    n = r.choice((1, 1, 2, 2, 2, 3, 3, 4)); ls = r.sample(LETTERS, n)
    lets = [(c, some(ls[:i], r.choice(ls[:i]) if i and r.random() < .6 else None)) for i, c in enumerate(ls)]
    last = some(ls, r.choice(ls[-2:]))
    if abs(through_letters((lets, last))) > 5000: continue
    q = " ".join(f"{r.choice(('Let', 'Let', 'Suppose'))} {c} = {spacing(t)}." for c, t in lets)
    qs.append((q + " " + r.choice(("What is {}?", "What is {}?", "Calculate {}.", "Give {}.", "What is the value of {}?")).format(spacing(last)), (lets, last)))
print(save(RUN, "letters_all", solved(qs, "polynomials__evaluate", through_letters), KEYS, "letters with + - * over one to four lines, some not needed", longest), round(time.time() - t0), flush=True)
qs = []
while len(qs) < 1_000_000:
    n = r.choice((5, 6, 6, 7, 7, 8, 8, 9)); t = str(number())
    for _ in range(n - 1): t += f" {r.choice('+-')} {number() if r.random() < .9 else -r.randint(1, 30)}"
    qs.append((r.choice(("What is {}?", "What is {}?", "Calculate {}.", "{}", "Evaluate {}.")).format(spacing(t)), t))
print(save(RUN, "chains", solved(qs, "arithmetic__add_sub_multiple", exact), KEYS, "chains of 5 to 9 small numbers", longest), round(time.time() - t0), flush=True)

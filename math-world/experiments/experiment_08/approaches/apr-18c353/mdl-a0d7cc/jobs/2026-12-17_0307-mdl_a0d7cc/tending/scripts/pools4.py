"""Joining, one step deeper: one or two whole numbers of the generator's questions replaced by a small expression equal to them
(a product, a product and a sum, or three numbers), in place or through one or two letters. The generator's answer stands;
code works out every expression and checks that the question comes back. The same kinds as before stay out."""
import os, random, re, time
from pools import save, solved, training_rows, longest_numbers
RUN, DATA, KEYS = (os.environ[k] for k in ("RUN", "DATA", "KEYS"))
t0, longest, r = time.time(), longest_numbers(DATA), random.Random(4)
KINDS = ["algebra__linear_2d", "algebra__sequence_next_term", "comparison__sort", "comparison__kth_biggest", "comparison__closest", "numbers__lcm",
         "arithmetic__div", "arithmetic__add_or_sub"]
WHOLE = re.compile(r"(?<![\w.^/*:\-])\d{1,4}(?![\w.*/:]*[\w*/:])(?!\.\d)")


def same_question(made):
    """made: (text with {0}, {1} where the numbers were, the expressions, the generator's question, its answer)."""
    import re
    text, sums, question, answer = made
    for i, s in enumerate(sums):
        if not re.fullmatch(r"[\d+\-*() ]+", s):
            raise ValueError(s)
        text = text.replace("{%d}" % i, str(eval(s, {"__builtins__": {}})))
    if text != question:
        raise ValueError(question)
    return answer


def express(n):
    k = r.random()
    if k < .35:
        p = [d for d in range(2, 13) if n % d == 0 and n // d > 1]
        if p: d = r.choice(p); return f"{d}*{n // d}" if r.random() < .5 else f"{n // d} * {d}"
    if k < .7:
        d, m = r.randint(2, 9), r.randint(2, max(2, min(40, n // 2))); z = n - d * m
        if z: return f"{d}*{m} {'+' if z > 0 else '-'} {abs(z)}"
    a, b = r.randint(1, max(2, n)), r.randint(1, 30); z = n - a - b
    return f"{a} + {b} {'+' if z >= 0 else '-'} {abs(z)}"


for kind in KINDS:
    qs = []
    for q, a in training_rows(DATA, kind, 280_000, 7):
        spots = [m for m in WHOLE.finditer(q) if 3 <= int(m[0]) <= 999]
        if not spots or "{" in q: continue
        spots = sorted(r.sample(spots, min(len(spots), r.choice((1, 1, 2)))), key=lambda m: m.start())
        free = [c for c in "abcdfghjklmnopqrstuvwxyz" if not re.search(rf"(?<![A-Za-z]){c}(?![A-Za-z])", q)]
        sums = [express(int(m[0])) for m in spots]
        blank, new, lets, at = "", "", "", 0
        for i, (m, s) in enumerate(zip(spots, sums)):
            blank += q[at:m.start()] + "{%d}" % i; new += q[at:m.start()]; at = m.end()
            if r.random() < .5 and len(free) > 2:
                c = free.pop(r.randrange(len(free))); lets += f"Let {c} = {s}. "; new += c
            else:
                before, after = q[:m.start()].rstrip()[-1:], q[m.end():].lstrip()[:1]
                operator = kind.startswith("arithmetic") or (before and before in "+-*/(") or (after and after in "+-*/)")
                new += f"({s})" if operator or r.random() < .3 else s
        qs.append((lets + new + q[at:], (blank + q[at:], sums, q, a)))
    name = "deep_" + kind.split("__")[1]
    note = save(RUN, name, solved(qs, kind, same_question), KEYS, "one or two numbers replaced by small expressions equal to them; the generator's answer", longest)
    print(name, note["questions"], note["dropped"], note["examples"][:4], round(time.time() - t0), flush=True)

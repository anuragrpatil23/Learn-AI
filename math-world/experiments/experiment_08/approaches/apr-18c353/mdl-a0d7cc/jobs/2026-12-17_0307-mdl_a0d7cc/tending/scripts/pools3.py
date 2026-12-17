"""Joining, taught across many kinds: the generator's own questions with one whole number replaced by a sum equal to it,
written in place or behind a letter. The generator's answer still holds, and code checks that the sum gives the number back.
Kept out: remainder, rounding, is_factor, comparing a pair, solving for one letter, functions and the common divisor,
which judge.py and judge2.py ask about. If joining is general, it should rise there too."""
import os, random, re, time
from pools import save, solved, training_rows, longest_numbers
RUN, DATA, KEYS = (os.environ[k] for k in ("RUN", "DATA", "KEYS"))
t0, longest, r = time.time(), longest_numbers(DATA), random.Random(3)
KINDS = ["arithmetic__mul", "arithmetic__div", "arithmetic__add_or_sub", "arithmetic__mul_div_multiple", "arithmetic__nearest_integer_root",
         "algebra__sequence_next_term", "algebra__linear_2d", "comparison__sort", "comparison__kth_biggest", "comparison__closest",
         "numbers__lcm", "numbers__is_prime", "numbers__list_prime_factors", "numbers__place_value"]
WHOLE = re.compile(r"(?<![\w.^/*:\-])\d{1,4}(?![\w.*/:]*[\w*/:])(?!\.\d)")  # a number by itself: no sign, part, power or factor


def same_question(made):
    """made: (text with # where the number was, first, sign, second, the generator's question, its answer)."""
    text, a, sign, b, question, answer = made
    if text.replace("#", str(a + b if sign == "+" else a - b)) != question:
        raise ValueError(question)
    return answer


for kind in KINDS:
    qs = []
    for q, a in training_rows(DATA, kind, 260_000, 5):
        spots = [m for m in WHOLE.finditer(q) if 3 <= int(m[0]) <= 2000]
        if not spots or "#" in q: continue
        m = r.choice(spots); n = int(m[0]); blank = q[:m.start()] + "#" + q[m.end():]
        if r.random() < .6: x = r.randint(1, n - 1); sign, y = "+", n - x
        else: y = r.randint(1, max(9, min(n, 99))); sign, x = "-", n + y
        s = f"{x} {sign} {y}" if r.random() < .75 else f"{x}{sign}{y}"
        left, right = q[:m.start()].rstrip()[-1:], q[m.end():].lstrip()[:1]
        if r.random() < .5:
            free = [c for c in "abcdfghjklmnopqrstuvwxyz" if not re.search(rf"(?<![A-Za-z]){c}(?![A-Za-z])", q)]
            if not free: continue
            c = r.choice(free); new = f"Let {c} = {s}. " + blank.replace("#", c)
        else:
            new = blank.replace("#", f"({s})" if left in "+-*/(=" and left or right in "+-*/)=" and right or r.random() < .3 else s)
        qs.append((new, (blank, x, sign, y, q, a)))
    name = "join_" + kind.split("__")[1]
    try: note = save(RUN, name, solved(qs, kind, same_question), KEYS, "a number replaced by a sum equal to it; the generator's answer", longest)
    except SystemExit as e: print(name, "NOT MADE:", e, flush=True); continue
    print(name, note["questions"], note["dropped"], note["examples"][:3], round(time.time() - t0), flush=True)

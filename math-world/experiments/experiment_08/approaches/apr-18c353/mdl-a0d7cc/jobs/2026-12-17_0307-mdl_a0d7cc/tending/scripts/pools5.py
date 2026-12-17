"""Long numbers (two numbers of any length, so a carry can run the whole way), times with more digits, and functions whose
argument is worked out behind a letter. A sum written inside the brackets, f(2 + 10), stays out, to see whether it follows."""
import os, random, re, time
from pools import save, solved, training_rows, longest_numbers
RUN, DATA, KEYS = (os.environ[k] for k in ("RUN", "DATA", "KEYS"))
t0, longest, r = time.time(), longest_numbers(DATA), random.Random(5)
print({k: longest[k] for k in ("arithmetic__add_or_sub", "arithmetic__mul", "polynomials__evaluate")}, flush=True)


def exact(text):
    import re
    if not re.fullmatch(r"[\d+\-*() ]+", text):
        raise ValueError(text)
    return eval(text, {"__builtins__": {}})


def same_question(made):
    """made: (text with # where the number was, the sum put there, the generator's question, its answer)."""
    import re
    text, s, question, answer = made
    if not re.fullmatch(r"[\d+\-* ]+", s) or text.replace("#", str(eval(s, {"__builtins__": {}}))) != question:
        raise ValueError(question)
    return answer


ofsize = lambda d: r.randint(10 ** (d - 1), 10 ** d - 1)
top, qs = min(10, longest["arithmetic__add_or_sub"]), []
while len(qs) < 900_000:
    d = r.randint(2, top); e = d if r.random() < .6 else r.randint(2, top)
    a, b, op = ofsize(d), ofsize(e), r.choice("+-"); neg = "-" if r.random() < .15 else ""
    t = f"{neg}{a} {op} {b}"
    how = r.choice(["What is {}?", "What is {}?", "Calculate {}.", "{}", "Work out {}."])
    q = how.format(t if r.random() < .7 else t.replace(" ", ""))
    if not neg and r.random() < .2: q = f"What is {a} {'plus' if op == '+' else 'minus'} {b}?"
    qs.append((q, t))
n = save(RUN, "long_add", solved(qs, "arithmetic__add_or_sub", exact), KEYS, "whole numbers of 2 to 10 digits, mostly of the same length", longest)
print("long_add", n["questions"], n["dropped"], n["examples"][:4], round(time.time() - t0), flush=True)
qs = []
while len(qs) < 900_000:
    d, e = r.choice(((2, 2), (2, 2), (2, 3), (3, 2), (3, 3), (1, 4), (1, 6), (4, 2))); a, b = ofsize(d), ofsize(e); neg = "-" if r.random() < .15 else ""
    t = f"{neg}{a} * {b}"
    qs.append((r.choice(["What is {}?", "Calculate {}.", "{}", "Work out {}."]).format(t if r.random() < .7 else t.replace(" ", "")) if r.random() < .75
               else r.choice([f"What is {neg}{a} times {b}?", f"Multiply {neg}{a} and {b}.", f"Product of {neg}{a} and {b}."]), t))
n = save(RUN, "long_times", solved(qs, "arithmetic__mul", exact), KEYS, "whole numbers of 1 to 6 digits multiplied", longest)
print("long_times", n["questions"], n["dropped"], n["examples"][:4], round(time.time() - t0), flush=True)
ARG = re.compile(r"(?<=[a-z]\()\d{1,3}(?=\))")
qs = []
for q, a in training_rows(DATA, "polynomials__evaluate", 900_000, 8):
    m = ARG.search(q)
    if not m or "#" in q or int(m[0]) < 2: continue
    v = int(m[0]); free = [c for c in "abcdfghjklmnopqrstuvwxyz" if not re.search(rf"(?<![A-Za-z]){c}(?![A-Za-z])", q)]
    c, x = r.choice(free), r.randint(1, max(1, v - 1))
    s = f"{x} + {v - x}" if r.random() < .5 else f"{v + x} - {x}"
    blank = q[:m.start()] + "#" + q[m.end():]
    qs.append((f"Let {c} = {s}. " + blank.replace("#", c), (blank, s, q, a)))
print(len(qs), "functions", flush=True)
n = save(RUN, "function_letter", solved(qs, "polynomials__evaluate", same_question), KEYS, "a function's argument worked out behind a letter", longest)
print("function_letter", n["questions"], n["dropped"], n["examples"][:4], round(time.time() - t0), flush=True)

"""The fixed questions and prompts every body gets (learn-ai experiment 6). Writes questions.json.

DeepMind questions: 200 per kind from interpolate and 200 from extrapolate, drawn with one seed. Qwen sees three solved
training questions of the same kind first (one easy, one medium, one hard; an extrapolation kind uses its base kind's),
as DeepMind's files write them: question line, answer line. Our models were trained on single questions and get no shots.

Sums: every body gets "What is <sum>?". For Qwen the three solved questions before a sum ("words") have no sign in them
at all, so the prompt doesn't favour a spelling. "spaced" and "tight" repeat the spacing family with solved sums written
that way, to see how much the prompt matters.
"""
import json, pathlib, re, sys
from fractions import Fraction

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from train import Split

SEED, N = 0, 200
RAW = ROOT / "data/mathematics_dataset-v1.0"
OPS = {"+": "arithmetic__add_or_sub", "-": "arithmetic__add_or_sub", "*": "arithmetic__mul", "/": "arithmetic__div"}
SPELL = {"a + b": "{} {} {}", "a+b": "{}{}{}", "a +b": "{} {}{}", "a+ b": "{}{} {}"}


def base_kind(k):
    return re.sub(r"_(big|longer|more|more_samples)$", "", k)


def train_lines(kind, level, n=2000):
    with open(RAW / f"train-{level}" / f"{kind}.txt") as f:
        t = [next(f).rstrip("\n") for _ in range(2 * n)]
    return list(zip(t[::2], t[1::2]))


def block(shots):
    return "".join(f"{q}\n{a}\n" for q, a in shots)


def right(a, op, b):
    """DeepMind's way of writing answers: whole numbers, or a fraction in lowest terms."""
    a, b = Fraction(a), Fraction(b)
    return str(a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a / b)


def main():
    pieces = json.loads((ROOT / "menu.json").read_text())["pieces"]
    shots, qs = {}, []
    for name in ("interpolate", "extrapolate"):
        s = Split(ROOT / "data/prepared" / name)
        r = np.random.default_rng(SEED)
        for k, kind in enumerate(s.kinds):
            for i in sorted(r.choice(np.where(s.kind == k)[0], N, replace=False).tolist()):
                ids, cut = s.question(i), int(s.sep[i])
                qs.append(dict(set=name, kind=kind, q="".join(pieces[j] for j in ids[:cut]),
                               a="".join(pieces[j] for j in ids[cut + 1:-1]), shots=base_kind(kind)))
    for kind in sorted({q["shots"] for q in qs}):
        r = np.random.default_rng([SEED, *kind.encode()])
        pick = []
        for level in ("easy", "medium", "hard"):
            t = train_lines(kind, level)
            pick.append(t[int(r.integers(len(t)))])
        shots[kind] = block(pick)

    r = np.random.default_rng(SEED + 1)
    for op, kind in OPS.items():
        word = [t for t in train_lines(kind, "easy") if not re.search(r"[-+*/]", t[0] + t[1])]
        shots[f"words {op}"] = block([word[i] for i in np.random.default_rng([SEED, len(kind)]).choice(len(word), 3, replace=False)])
        ex = [(int(r.integers(10, 100)), int(r.integers(1, 10))) for _ in range(3)]
        if op == "/":
            ex = [(a * b, b) for a, b in ex]
        for style, f in (("spaced", "{} {} {}"), ("tight", "{}{}{}")):
            shots[f"{style} {op}"] = block([(f"What is {f.format(a, op, b)}?", right(a, op, b)) for a, b in ex])

    def add(set_, op, a, b, spell="a + b", style="words", **more):
        qs.append(dict(set=set_, kind=f"{op}", q=f"What is {SPELL[spell].format(a, op, b)}?", a=right(a, op, b),
                       shots=f"{style} {op}", spell=spell, first=a, second=b, style=style, **more))

    one = [(a, b) for a in range(1, 10) for b in range(1, 10)]
    two = [(a, b) for a in range(10, 100) for b in range(1, 10)]
    two = [two[i] for i in sorted(r.choice(len(two), 200, replace=False))]
    for op in OPS:
        for style in ("words", "spaced", "tight"):
            for spell in SPELL:
                for digits, pairs in ((1, one), (2, two)):
                    for a, b in pairs:
                        add("spacing", op, a, b, spell, style, digits=digits)
    for a in range(10):          # every digit in the same place, first number and second number
        for b in range(10):
            add("digits", "+", a, b)
    lo, hi = {1: 1, 2: 10}, {1: 10, 2: 100}
    for op in OPS:               # one against two digits, on either side
        for da in (1, 2):
            for db in (1, 2):
                for _ in range(100):
                    add("length", op, int(r.integers(lo[da], hi[da])), int(r.integers(lo[db], hi[db])), size=f"{da}x{db}")
    for op in OPS:               # the app's own members, exactly
        add("app", op, 8, 2, family="operators")
    for a in (4, 14, 7, 17):
        add("app", "+", a, 3, family="length")
    for d in range(10):
        add("app", "+", d, 3, family="digits")
    for sp in SPELL:
        add("app", "+", 4, 3, sp, family="spacing")
    for i, q in enumerate(qs):
        q["id"] = i
    out = pathlib.Path(__file__).with_name("questions.json")
    out.write_text(json.dumps(dict(seed=SEED, shots=shots, questions=qs), indent=0))
    import collections
    print(collections.Counter(q["set"] for q in qs), len({q["kind"] for q in qs if q["set"] == "interpolate"}), out.stat().st_size)
    for k in ("words +", "words *", "words /", "spaced /", "tight +", "arithmetic__add_or_sub", "numbers__is_prime"):
        print(repr(k), repr(shots[k]))


main()

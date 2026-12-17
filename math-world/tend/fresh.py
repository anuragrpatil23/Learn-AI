"""Cases the model was never shown, to tell a rule it has learnt from a case it has patched (learn-ai experiment 8).

  from fresh import spellings, random_sums, check
  sums = random_sums(200, numbers=(2, 3), digits=(1, 2), ops="+-", seed=1)      [("4+3", 7), ...], worked out exactly
  cases = spellings(sums)                                                       each in every wording and spacing below
  check(RUN, STEP, cases, KEYS)                                                 prints the share right for each label

A case is (question, answer, label) or (question, answer, label, group), so any other list of them works too: your own wordings, kinds and sizes.
`check` leaves out test-set questions (guard.py) and anything in the run's pools. If one of a group is left out, the
whole group is, so every label is asked the same sums. It writes the rest to
fresh/asked.txt, which pools.py keeps out of practice from then on. Cases may go beyond the sizes practice is allowed.
It also counts exact repeats of the training text's bare sums as fresh: it can't look all 112 million up.
"""
import collections, json, pathlib, random, re, sys
from fractions import Fraction

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tend")); sys.path.insert(0, str(ROOT / "interp"))
from guard import Guard  # noqa: E402

WORDINGS = {"What is": "What is {}?", "Calculate": "Calculate {}.", "bare": "{}", "in brackets": "What is ({})?",
            "Let x": "Let x = {}. What is x?", "value of": "What is the value of {}?"}
SPACINGS = {"spaced": " {} ", "tight": "{}", "space before": " {}", "space after": "{} "}


def worked_out(text):
    """The exact value of a sum written with + - * / and brackets, as DeepMind writes it: 7, -3/4."""
    if not re.fullmatch(r"[\d+\-*/() ]+", text):
        raise ValueError(text)
    return str(eval(re.sub(r"\d+", lambda m: f"Fraction({m.group()})", text), {"Fraction": Fraction, "__builtins__": {}}))


def random_sums(n, numbers=(2, 2), digits=(1, 2), ops="+-", seed=0):
    r, out = random.Random(seed), []
    for _ in range(100 * n):
        if len(out) == n:
            break
        text = ""
        for i in range(r.randint(*numbers)):
            d = r.randint(*digits)
            text += (r.choice(ops) if i else "") + str(r.randint(10 ** (d - 1), 10 ** d - 1))
        if text not in out:
            out.append(text)
    return [(t, worked_out(t)) for t in out]


def spellings(sums, wordings=WORDINGS, spacings=SPACINGS):
    return [(wordings[w].format(re.sub(r"[+\-*/]", lambda m: spacings[s].format(m.group()), t)), a, f"{w}, {s}", t)
            for w in wordings for s in spacings for t, a in sums]


def check(run, step, cases, keys, dev="cpu", show=2):
    """{label: (right, asked)}. Also prints `show` wrong replies a label."""
    import evaluate as Ev
    from look import at
    from measure import Few, text
    from pools import encode
    run, squeeze = pathlib.Path(run), lambda q: "".join(q.split())
    shown = {squeeze(q) for f in run.glob("pools/*.txt") for q in f.read_text().splitlines()}
    blocked = Guard(keys).blocked([c[0] for c in cases])
    out = [b or squeeze(c[0]) in shown for c, b in zip(cases, blocked)]
    gone = {c[3] for c, o in zip(cases, out) if o and len(c) > 3}
    keep = [c[:3] for c, o in zip(cases, out) if not o and not (len(c) > 3 and c[3] in gone)]
    (run / "fresh").mkdir(exist_ok=True)
    with open(run / "fresh" / "asked.txt", "a") as f:
        f.write("".join(q + "\n" for q, _, _ in keep))
    net = at(run, step, dev).net
    few = Few([encode(q, a, "") for q, a, _ in keep], [0] * len(keep), [""])
    right, asked, wrong = collections.Counter(), collections.Counter(), collections.defaultdict(list)
    for (q, a, label), (ok, _, row) in zip(keep, Ev.greedy(net, few, np.arange(len(keep)), dev, 1, batch=256)):
        asked[label] += 1; right[label] += ok
        if not ok and len(wrong[label]) < show:
            wrong[label].append(f"{q} {a}, not {text(row)}")
    print(f"step {step}: {len(keep)} asked, {len(cases) - len(keep)} left out (in a test set or a pool, or of the same group as one)")
    for label in asked:
        print(f"  {right[label]:4d} of {asked[label]:4d}  {label}   {'; '.join(wrong[label])}")
    with open(run / "fresh" / "results.jsonl", "a") as f:
        f.write(json.dumps(dict(step=int(step), right=right, asked=asked)) + "\n")
    return {k: (right[k], asked[k]) for k in asked}

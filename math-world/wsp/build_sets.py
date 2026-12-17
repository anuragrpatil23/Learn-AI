"""Write the sets once, with a fixed seed (learn-ai experiment 7). Refuses to write over them.

Sums are "What is a+b?" and "What is a-b?", a and b from 1 to 99, no sum in two sets.
  train.json               10 tight sums, one-digit first number, and the same 10 spaced
  private/validation.json  300 tight sums
  private/test.json        1,000 tight sums, and the same 1,000 spaced
  private/noharm.json      2,000 places in DeepMind's interpolate set, spread evenly over its kinds
Half of validation and test have a one-digit first number, the failing case.
"""
import json, random

import numpy as np

from core import HERE, PRIVATE, ROOT, sha256

SEED = 20261217
# (digits of a, digits of b): how many sums in validation, in test. + and - in equal halves.
CELLS = {(1, 1): (40, 100), (1, 2): (110, 400), (2, 1): (74, 250), (2, 2): (76, 250)}
TRAIN = {(1, 1): 6, (1, 2): 4}


def text(a, op, b, spaced):
    s = " " if spaced else ""
    return [f"What is {a}{s}{op}{s}{b}?", str(a + b if op == "+" else a - b)]


def main():
    if (HERE / "train.json").exists():
        raise SystemExit("The sets exist already.")
    r = random.Random(SEED)
    span = {1: range(1, 10), 2: range(10, 100)}
    train, val, test = [], [], []
    for (da, db), (nv, nt) in CELLS.items():
        ntr = TRAIN.get((da, db), 0)
        for op in "+-":
            every = [(a, op, b) for a in span[da] for b in span[db]]
            r.shuffle(every)
            if (da, db, op) == (1, 1, "+"):  # the sum this experiment is named for is a train example
                every.remove((4, "+", 3)); every.insert(0, (4, "+", 3))
            i, j = ntr // 2, ntr // 2 + nv // 2
            train += every[:i]; val += every[i:j]; test += every[j:j + nt // 2]
    for s in (train, val, test):
        r.shuffle(s)
    assert (len(train), len(val), len(test)) == (10, 300, 1000) and len(set(train + val + test)) == 1310

    d = ROOT / "data" / "prepared" / "interpolate"
    kind, kinds = np.load(d / "kind.npy"), json.loads((d / "kinds.json").read_text())
    g = np.random.default_rng(SEED)
    per, extra = divmod(2000, len(kinds))
    more = set(g.choice(len(kinds), extra, replace=False).tolist())
    idx = np.concatenate([g.choice(np.where(kind == k)[0], per + (k in more), replace=False) for k in range(len(kinds))])

    PRIVATE.mkdir(exist_ok=True)
    both = lambda s: dict(tight=[text(*x, False) for x in s], spaced=[text(*x, True) for x in s])
    out = {HERE / "train.json": both(train), PRIVATE / "validation.json": dict(tight=both(val)["tight"]),
           PRIVATE / "test.json": both(test), PRIVATE / "noharm.json": dict(index=sorted(map(int, idx)))}
    for p, x in out.items():
        p.write_text(json.dumps(x, indent=0))
    (HERE / "sets.sha256").write_text("".join(f"{sha256(p)}  {p.relative_to(HERE)}\n" for p in out))
    print((HERE / "sets.sha256").read_text())


if __name__ == "__main__":
    main()

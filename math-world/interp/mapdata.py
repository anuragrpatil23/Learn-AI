"""Sampled test questions and plain facts about each position (learn-ai experiment 5, the map)."""
import json

import numpy as np

from hooks import ROOT

OPS = set("+-*/=<>")
DIG = set("0123456789")
show = lambda p: "space" if p == " " else f"'{p}'"


def sample(per_kind, seed=0):
    d = ROOT / "data" / "prepared" / "interpolate"
    tok = np.memmap(d / "tokens.bin", dtype=np.uint16, mode="r")
    off, kind, kinds = np.load(d / "offsets.npy"), np.load(d / "kind.npy"), json.loads((d / "kinds.json").read_text())
    r = np.random.default_rng(seed)
    out = []
    for k in range(len(kinds)):
        for i in r.choice(np.where(kind == k)[0], per_kind, replace=False):
            out.append((kinds[k], tok[off[i]:off[i + 1]].astype(int).tolist()))
    return out


def structure(p):
    """Facts about each position of one question, as {name: [bool]}; p is the list of pieces."""
    n = len(p)
    dig = [x in DIG for x in p]
    start = [dig[i] and not (i and dig[i - 1]) for i in range(n)]
    place, k = [0] * n, 0
    for i in range(n):
        k = k + 1 if dig[i] else 0
        place[i] = k
    last = [dig[i] and not (i + 1 < n and dig[i + 1]) for i in range(n)]
    prv = lambda i: p[i - 1] if i else ""
    nxt = lambda i: p[i + 1] if i + 1 < n else ""
    sep = p.index("<sep>")
    word = [len(x) > 1 and x.isalpha() for x in p]
    f = {
        "a digit": dig,
        "the first digit of a number": start,
        "the second digit of a number": [x == 2 for x in place],
        "the third digit of a number": [x == 3 for x in place],
        "the fourth or later digit of a number": [x > 3 for x in place],
        "the last digit of a number": last,
        "a one-digit number": [a and b for a, b in zip(start, last)],
        "a first digit right after an operator (no space)": [start[i] and prv(i) in OPS for i in range(n)],
        "an operator": [x in OPS for x in p],
        "an operator touching the number before it": [p[i] in OPS and prv(i) in DIG for i in range(n)],
        "the space before a number": [p[i] == " " and nxt(i) in DIG and nxt(i) != "" for i in range(n)],
        "the space after a number": [p[i] == " " and prv(i) in DIG and prv(i) != "" for i in range(n)],
        "the space before an operator": [p[i] == " " and nxt(i) in OPS and nxt(i) != "" for i in range(n)],
        "the space after an operator": [p[i] == " " and prv(i) in OPS and prv(i) != "" for i in range(n)],
        "a word": word,
        "a single letter": [len(x) == 1 and x.isalpha() for x in p],
        "the answer": [i > sep for i in range(n)],
        "the first answer piece": [i == sep + 1 for i in range(n)],
        "the first three pieces": [i < 3 for i in range(n)],
    }
    return {k: np.array(v, bool) for k, v in f.items()}, np.array(start), np.array(place)

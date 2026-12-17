"""Keeps the test sets out of practice (learn-ai experiment 8).

  python tend/guard.py build <prepared dir> <out keys.npy> <test.jsonl> ...     once per machine

A key is 8 bytes standing for a question's text with its spaces taken out, so a test question written tight or wide is
caught too. A question with its numbers in another order, or other words around them, is not caught.
The keys cover DeepMind's interpolate and extrapolate sets, every jsonl named (dat-6d147b, the outside sets), and every
sum of the spacing tests: all one-digit sums (experiment 5) and the sums of experiment 7's validation and test sets.
Nobody needs to open those sets to use this.
"""
import hashlib, json, pathlib, sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import menu as Me   # noqa: E402
import train as T   # noqa: E402


def key(question):
    return int.from_bytes(hashlib.sha256("".join(question.split()).encode()).digest()[:8], "little")


def build(data, out, files):
    pieces, _, _ = Me.load(ROOT / "menu.json")
    keys, counts = [], {}
    for name in ("interpolate", "extrapolate"):
        s = T.Split(pathlib.Path(data) / name)
        keys += [key("".join(pieces[j] for j in s.question(i)[:s.sep[i]])) for i in range(s.n)]
        counts[name] = s.n
    for f in files:
        rows = [json.loads(x)["question"] for x in open(f)]
        keys += [key(q) for q in rows]
        counts[pathlib.Path(f).name] = len(rows)
    sums = {f"{a}{s}{b}" for a in range(1, 10) for b in range(1, 10) for s in "+-"}
    for name in ("validation", "test"):
        for q, _ in json.loads((ROOT / "wsp" / "private" / f"{name}.json").read_text())["tight"]:
            sums.add(q[len("What is "):-1])
    keys += [key(f) for x in sums for f in (f"What is {x}?", f"Calculate {x}.")]
    counts["spacing sums"] = len(sums)
    np.save(out, np.unique(np.array(keys, np.uint64)))
    print(json.dumps(counts))


class Guard:
    def __init__(self, path):
        self.keys = np.load(path)

    def blocked(self, questions):
        k = np.array([key(q) for q in questions], np.uint64)
        at = np.minimum(np.searchsorted(self.keys, k), len(self.keys) - 1)
        return self.keys[at] == k


if __name__ == "__main__":
    if sys.argv[1:2] != ["build"]:
        sys.exit(__doc__)
    build(sys.argv[2], sys.argv[3], sys.argv[4:])

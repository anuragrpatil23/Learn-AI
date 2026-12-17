"""Every pool against the size limits: digits in all its numbers together, how many numbers, and its length in pieces
against the longest training question of its kind (all 112 million)."""
import json, os, pathlib, re
import numpy as np
R, D = pathlib.Path(os.environ["RUN"]), pathlib.Path(os.environ["DATA"]) / "train"
kinds, kind, sep = json.loads((D / "kinds.json").read_text()), np.load(D / "kind.npy", mmap_mode="r"), np.load(D / "sep.npy", mmap_mode="r")
longest = np.zeros(len(kinds), int)
for at in range(0, len(sep), 4_000_000): np.maximum.at(longest, np.asarray(kind[at:at + 4_000_000]).astype(int), np.asarray(sep[at:at + 4_000_000]).astype(int))
read = {}
for f in sorted((R / "pools").glob("*.npz")):
    z = np.load(f); k = str(z["kind"]); qs = f.with_suffix(".txt").read_text().splitlines()
    two, more, count, over2, over3 = 0, 0, 0, 0, 0
    for q in qs:
        n = re.findall(r"\d+(?:\.\d+)?", q); d = sum(len(x.replace(".", "")) for x in n)
        count = max(count, len(n))
        if len(n) <= 2: two = max(two, d); over2 += d > (11 if "mul" in k or "times" in f.stem else 17)
        else: more = max(more, d); over3 += d > 20
    m = longest[kinds.index(k)]
    print(f"{f.stem:32s} {k.split('__')[1]:22s} digits in 2 numbers max {two:2d} (over: {over2}); in 3+ max {more:2d} (over 20: {over3}); numbers max {count}; pieces max {int(z['sep'].max())} against {m} (over: {int((z['sep'] > m).sum())} of {len(qs)})", flush=True)

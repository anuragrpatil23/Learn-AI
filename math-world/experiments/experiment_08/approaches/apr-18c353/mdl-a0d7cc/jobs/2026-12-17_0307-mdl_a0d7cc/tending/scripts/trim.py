"""Copies of the pools in use, t_<name>, without any question past the size limits: longer in pieces than the longest
training question of its kind; two numbers with over 17 digits together (11 for times); three or more with over 20 (sums only)."""
import json, os, pathlib, random, re, time
import numpy as np
from pools import save, solved, longest_numbers
R, D = pathlib.Path(os.environ["RUN"]), pathlib.Path(os.environ["DATA"]) / "train"
kinds, kind, sep = json.loads((D / "kinds.json").read_text()), np.load(D / "kind.npy", mmap_mode="r"), np.load(D / "sep.npy", mmap_mode="r")
longest = np.zeros(len(kinds), int)
for at in range(0, len(sep), 4_000_000): np.maximum.at(longest, np.asarray(kind[at:at + 4_000_000]).astype(int), np.asarray(sep[at:at + 4_000_000]).astype(int))
for name in ("programs", "decimals", "function_letter", "letters_all", "deep_linear_2d", "deep_sort", "deep_kth_biggest", "deep_closest", "deep_lcm", "deep_div", "deep_add_or_sub"):
    z = np.load(R / "pools" / f"{name}.npz"); k = str(z["kind"]); qs = (R / "pools" / f"{name}.txt").read_text().splitlines()
    tokens, off, s = z["tokens"], z["offsets"], z["sep"]; limit = longest[kinds.index(k)]
    ok = s <= limit
    for i, q in enumerate(qs):
        n = re.findall(r"\d+(?:\.\d+)?", q); d = sum(len(x.replace(".", "")) for x in n)
        if len(n) <= 2 and d > 17 or k.startswith("arithmetic") and d > 20: ok[i] = False
    keep = np.flatnonzero(ok); new = f"t_{name}"
    np.savez(R / "pools" / f"{new}.npz", name=new, kind=k, tokens=np.concatenate([tokens[off[i]:off[i + 1]] for i in keep]),
             offsets=np.concatenate([[0], np.cumsum(off[keep + 1] - off[keep])]).astype(np.int64), sep=s[keep])
    (R / "pools" / f"{new}.txt").write_text("\n".join(qs[i] for i in keep))
    (R / "pools" / f"{new}.json").write_text(json.dumps(dict(name=new, kind=k, why=f"{name} without the questions past the size limits", answers_from=f"as {name}", questions=len(keep), dropped={"past the size limits": int((~ok).sum())}, longest_pieces=int(s[keep].max()), limit=int(limit)), indent=1))
    print(new, len(keep), "dropped", int((~ok).sum()), "longest", int(s[keep].max()), "of", limit, flush=True)


def exact(text):
    import re
    if not re.fullmatch(r"[\d+\- ]+", text):
        raise ValueError(text)
    return eval(text, {"__builtins__": {}})


r, qs, size = random.Random(17), [], lambda d: r.randint(10 ** (d - 1), 10 ** d - 1)
while len(qs) < 800_000:
    if r.random() < .75:
        d, e = r.choice(((8, 8), (7, 7), (6, 6), (5, 5), (9, 8), (8, 9), (9, 7), (10, 7), (10, 6), (4, 4), (6, 8), (3, 9), (11, 6), (12, 5), (5, 8)))
        t = f"{size(d)} {r.choice('+-')} {size(e)}"
    else:
        ds = [r.randint(2, 7) for _ in range(3)]
        if sum(ds) > 20: continue
        t = f"{size(ds[0])} {r.choice('+-')} {size(ds[1])} {r.choice('+-')} {size(ds[2])}"
    qs.append((r.choice(("What is {}?", "What is {}?", "Calculate {}.", "{}", "Work out {}.")).format(t if r.random() < .75 else t.replace(" ", "")), t))
n = save(R, "long17", solved(qs, "arithmetic__add_or_sub", exact), os.environ["KEYS"], "two whole numbers of at most 17 digits together, or three of at most 20", longest_numbers(os.environ["DATA"]))
worst = max(sum(map(len, re.findall(r"\d+", q))) for q in (R / "pools" / "long17.txt").read_text().splitlines() if len(re.findall(r"\d+", q)) == 2)
print("long17", n["questions"], n["dropped"], n["examples"][:4], "most digits in two numbers", worst, flush=True)

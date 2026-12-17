"""Make a pool of new questions for a run (learn-ai experiment 8).

  from pools import respace, reword, zone, solved, save, longest_numbers
  save(RUN, "a_name", respace(DATA, "arithmetic__mixed", change, 200_000, seed=1), KEYS, "why", longest_numbers(DATA))

The tender chooses the questions; a rule gives the answers, never the tender. Four ways to make a pool:
  respace(...)  training questions with their spaces changed; the generator's own answers
  reword(...)   training questions in other words, with the same numbers; the generator's own answers. Changing what is
                asked is the one mistake it can't catch, so read the 10 examples
  zone(...)     DeepMind's generator at the levels of rl_env/zone.py, which stop below the extrapolation set
  solved(...)   questions of the tender's own, each answered by a function that works it out (fresh.worked_out for sums);
                the function's text is kept in <pool>.json
`save` refuses or drops: a question in a test set, with its spaces or without them (guard.py); one longer than the
training text's longest (187 pieces); numbers, signs or letters beyond what the rules allow (too_far). What was dropped
is counted in <pool>.json, beside 10 examples.
"""
import collections, inspect, json, pathlib, re, sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "rl_env")); sys.path.insert(0, str(ROOT / "tend"))
import menu as Me     # noqa: E402
import train as T     # noqa: E402
from guard import Guard  # noqa: E402

PIECES, INDEX, WORDS = Me.load(ROOT / "menu.json")
END, SEP = 1, 2
LONGEST = 187
NUMBERS_IN_SUM, NUMBERS_IN_SORT, LETTERS = 9, 8, 4  # the generator zone's tops; extrapolation starts at 10, 9 and 5
NAMED = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}


def encode(q, a, kind):
    cut = lambda t: [INDEX[p] for p in Me.cut(t, kind, WORDS)]
    x = cut(q)
    return x + [SEP] + cut(a) + [END], len(x)


def too_far(q, kind):
    numbers = re.findall(r"\d+(?:\.\d+)?", q)
    if kind.startswith(("arithmetic__add_or_sub", "arithmetic__add_sub_multiple", "arithmetic__mul")) and "mul_div" not in kind and "_in_base" not in kind:
        # DeepMind's big sums are big in the digits of both numbers together, not in either one. The most in training text:
        most = 20 if len(numbers) > 2 else 11 if kind.startswith("arithmetic__mul") else 17
        if sum(len(x.replace(".", "").lstrip("0")) or 1 for x in numbers) > most:
            return f"more than {most} digits in all"
    if kind.startswith("arithmetic__") and len(numbers) > NUMBERS_IN_SUM:
        return "more numbers than the generator zone"
    if kind.startswith("comparison__") and len(numbers) > NUMBERS_IN_SORT + 1:
        return "more numbers than the generator zone"
    if kind.startswith("probability__"):
        m = re.search(r"\b(two|three|four|five|six|seven|eight)\b", q, re.I)
        if m and NAMED[m.group(1).lower()] > LETTERS:
            return "more letters than the training text"
    return None


def training_rows(data, kind, n, seed):
    s = T.Split(pathlib.Path(data) / "train")
    where = np.where(s.kind == s.kinds.index(kind))[0]
    for i in np.random.default_rng(seed).choice(where, min(n, len(where)), replace=False):
        t, c = s.question(i), int(s.sep[i])
        yield "".join(PIECES[j] for j in t[:c]), "".join(PIECES[j] for j in t[c + 1:-1])


class Items(list):
    """(question, answer, kind) rows that remember where their answers came from."""
    def __init__(self, rows, source):
        super().__init__(rows)
        self.source = source


def respace(data, kind, change, n, seed):
    out = []
    for q, a in training_rows(data, kind, n, seed):
        new = change(q)
        if new is None or new == q:
            continue
        if "".join(new.split()) != "".join(q.split()):
            raise SystemExit(f"respace may only change spaces: {q!r} became {new!r}")
        out.append((new, a, kind))
    return Items(out, "the generator's, spaces changed")


def reword(data, kind, change, n, seed):
    digits = lambda t: sorted(re.findall(r"\d+", t))
    out = []
    for q, a in training_rows(data, kind, n, seed):
        new = change(q)
        if new is None or new == q:
            continue
        if digits(new) != digits(q):
            raise SystemExit(f"reword must keep the numbers: {q!r} became {new!r}")
        out.append((new, a, kind))
    return Items(out, "the generator's, question reworded")


def zone(kind, level, n, seed):
    import zone as Z
    return Items([(p["question"], p["answer"], kind) for p in Z.generate(kind, level, n, seed)], f"the generator, {kind} level {level}")


def solved(questions, kind, solve):
    """questions: [(text, what solve needs)], such as ("Let x = 4+3. What is x?", "4+3"). solve(that) gives the answer."""
    return Items([(q, str(solve(x)), kind) for q, x in questions], "worked out by:\n" + inspect.getsource(solve))


def longest_numbers(data=None):
    """measure_longest's answer for dat-ba8885, worked out once and kept in longest.json."""
    return json.loads((ROOT / "tend" / "longest.json").read_text())


def measure_longest(data):
    """Per kind, the most digits in a row over the training probes' kinds: a sample of 4,000 a kind."""
    out = {}
    s = T.Split(pathlib.Path(data) / "train")
    digit = np.array([p.isdigit() and len(p) == 1 for p in PIECES])
    for k, kind in enumerate(s.kinds):
        best = 0
        for i in np.random.default_rng(0).choice(np.where(s.kind == k)[0], 4000, replace=False):
            run = 0
            for d in digit[s.question(i)]:
                run = run + 1 if d else 0
                best = max(best, run)
        out[kind] = best
    return out


def save(run, name, items, keys, why, longest):
    """longest: longest_numbers(data). Writes <run>/pools/<name>.npz and <name>.json."""
    if not re.fullmatch(r"[a-z0-9_]+", name):
        raise SystemExit("a pool's name is small letters, digits and _")
    if not isinstance(items, Items):
        raise SystemExit("a pool comes from respace, reword, zone or solved, so that its answers come from a rule")
    d = pathlib.Path(run) / "pools"
    d.mkdir(parents=True, exist_ok=True)
    if (d / f"{name}.npz").exists():
        raise SystemExit(f"pool {name} exists; give a new pool a new name")
    kinds = {k for _, _, k in items}
    if len(kinds) != 1:
        raise SystemExit("a pool holds one kind")
    kind = kinds.pop()
    dropped, kept, seen = collections.Counter(), [], set()
    asked = pathlib.Path(run) / "fresh" / "asked.txt"  # what the tender judges by (fresh.py) is never practised
    asked = {"".join(q.split()) for q in asked.read_text().splitlines()} if asked.exists() else set()
    bad = Guard(keys).blocked([q for q, _, _ in items]) if items else []
    for (q, a, _), b in zip(items, bad):
        far = too_far(q, kind)
        t, c = encode(q, a, kind)
        if b: dropped["in a test set"] += 1
        elif "".join(q.split()) in asked: dropped["kept for judging"] += 1
        elif far: dropped[far] += 1
        elif len(t) > LONGEST + 2: dropped["longer than any training question"] += 1
        elif max(map(len, re.findall(r"\d+", q)), default=0) > longest.get(kind, 0): dropped["a longer number than the kind's training text"] += 1
        elif q in seen: dropped["twice"] += 1
        else:
            seen.add(q); kept.append((t, c, q, a))
    if len(kept) < 1000:  # 250 are kept as its probes
        raise SystemExit(f"only {len(kept)} questions left; dropped {dict(dropped)}")
    np.savez(d / f"{name}.npz", name=name, kind=kind, tokens=np.concatenate([np.array(t, np.uint16) for t, *_ in kept]),
             offsets=np.concatenate([[0], np.cumsum([len(t) for t, *_ in kept])]).astype(np.int64),
             sep=np.array([c for _, c, *_ in kept], np.int16))
    (d / f"{name}.txt").write_text("\n".join(q for *_, q, _ in kept))
    note = dict(name=name, kind=kind, why=why, answers_from=items.source, questions=len(kept), dropped=dict(dropped), examples=[(q, a) for *_, q, a in kept[:10]])
    (d / f"{name}.json").write_text(json.dumps(note, indent=1))
    return note

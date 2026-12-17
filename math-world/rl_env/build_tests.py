"""Our own frozen test set (learn-ai experiment 4). Run with .venv/bin/python rl_env/build_tests.py <stage>.
  make    draw the questions, check every answer from its text, and note overlaps with DeepMind's files
  freeze  write data/new_tests/*.jsonl and rl_env/blocked.bin
Parts: further_out (the RL kinds, beyond DeepMind's extrapolation settings), held_out_in_range and
held_out_extrapolate (kinds RL never sees, at DeepMind's interpolate and extrapolate settings).
"""
import collections, hashlib, json, multiprocessing as mp, os, pathlib, pickle, sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import menu as M
import gen_problems as P
import recompute as R

SEED, KEEP, DRAW, PIECE = 20261217, 2000, 2200, 100
DATA = ROOT / "data" / "mathematics_dataset-v1.0"
OUT = ROOT / "data" / "new_tests"
RAW = OUT / "drawn.pkl"
GEN = "mathematics_dataset 7f13bf6, sympy 1.4, seed %d" % SEED
HELD = {"comparison__kth_biggest": "_more", "comparison__closest": "_more", "arithmetic__mixed": "_longer",
        "numbers__round_number": "_big", "algebra__polynomial_roots": "_big"}
SETS = ([("further_out", k) for k in P.FURTHER] + [("held_out_in_range", k) for k in HELD]
        + [("held_out_extrapolate", k + e) for k, e in HELD.items()])


def draw(job):
    part, kind, piece = job
    P.seed_all("tests", SEED, part, kind, piece)
    if part == "further_out":
        one = lambda: P.further_problem(kind)
    else:
        f = P.deepmind("interpolate" if part == "held_out_in_range" else "extrapolate")[kind]
        one = lambda: P.sample(f)
    made = [one() for _ in range(PIECE)]
    return job, made, [(kind, q, a) for q, a in made if not R.right(kind, q, a)]


def _start(wanted):
    global WANTED
    WANTED = wanted


def scan(path):
    with open(path) as f:
        return path.parent.name, path.stem, WANTED & {l.rstrip("\n") for i, l in enumerate(f) if i % 2 == 0}


def make():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(p, k, i) for p, k in SETS for i in range(DRAW // PIECE)]
    sets, wrong = collections.defaultdict(list), []
    # a fresh process per piece: sympy draws from the same random stream, how much depends on what its cache holds
    with mp.Pool(10, maxtasksperchild=1) as pool:
        for (p, k, _), made, bad in pool.imap(draw, jobs):
            sets[p, k] += made
            wrong += bad
    print("drawn", sum(map(len, sets.values())), "answers that disagree with the recomputation:", len(wrong), wrong[:5], flush=True)
    wanted = {q for s in sets.values() for q, _ in s}
    files = sorted(DATA.glob("*/*.txt"), key=lambda f: -f.stat().st_size)
    hits = collections.defaultdict(set)
    with mp.Pool(8, _start, (wanted,)) as pool:
        for split, kind, found in pool.imap_unordered(scan, files):
            for q in found:
                hits[q].add(split + "/" + kind)
    RAW.write_bytes(pickle.dumps((dict(sets), dict(hits), wrong)))
    for key, s in sets.items():
        first = [q for q, _ in s]
        print(*key, "drawn", len(s), "repeats", len(s) - len(set(first)),
              "in training files", sum(any(h.startswith("train") for h in hits[q]) for q in set(first)),
              "in interpolate/extrapolate", sum(any(not h.startswith("train") for h in hits[q]) for q in set(first)), flush=True)


def freeze():
    sets, hits, wrong = pickle.loads(RAW.read_bytes())
    assert not wrong, wrong[:5]
    pieces, index, words = M.load(ROOT / "menu.json")
    outside, spelled, seen = collections.Counter(), collections.Counter(), set()
    lines = collections.defaultdict(list)
    for part, kind in SETS:
        kept = []
        for q, a in sets[part, kind]:
            if q in seen or hits.get(q):
                continue
            seen.add(q)
            kept.append((q, a))
            if len(kept) == KEEP:
                break
        assert len(kept) == KEEP, (part, kind, len(kept))
        setting = {"further_out": "beyond extrapolation, rl_env/gen_problems.py FURTHER",
                   "held_out_in_range": "DeepMind's interpolate settings",
                   "held_out_extrapolate": "DeepMind's extrapolate settings"}[part]
        longest = 0
        for q, a in kept:
            for t in (q, a):
                cut = M.cut(t, kind, words)
                assert "".join(cut) == t
                outside.update(c for c in cut if c not in index)
                spelled.update(w for w, cand in M.runs(t, kind) if cand and w not in words)
            longest = max(longest, len(M.cut(a, kind, words)))
            lines[part].append(json.dumps(dict(question=q, answer=a, kind=kind, part=part, source=GEN + "; " + setting)))
        print(part, kind, KEEP, "longest question", max(len(q) for q, _ in kept), "characters, longest answer", longest, "pieces")
    print("pieces outside the menu:", dict(outside), "| words spelled letter by letter:", dict(spelled))
    shas = {}
    for part, ls in list(lines.items()) + [("all", [l for p in lines for l in lines[p]])]:
        body = ("\n".join(ls) + "\n").encode()
        (OUT / (part + ".jsonl")).write_bytes(body)
        shas[part + ".jsonl"] = dict(questions=len(ls), sha256=hashlib.sha256(body).hexdigest())
    (OUT / "sha256.json").write_text(json.dumps(shas, indent=1))
    print(json.dumps(shas, indent=1))
    # what generate() refuses: our tests, and DeepMind's two test splits for the RL kinds
    block = {P.key(q) for q in seen}
    for k in P.SETTINGS:
        for f in DATA.glob("*terpolate/" + k + "*.txt"), DATA.glob("extrapolate/" + k + "*.txt"):
            for path in f:
                block |= {P.key(q) for q in path.read_text().splitlines()[::2]}
    (HERE / "blocked.bin").write_bytes(b"".join(sorted(block)))
    print("blocked", len(block), "questions")


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":  # sympy's order of work follows string hashes, random in each run unless fixed
        os.execve(sys.executable, [sys.executable] + sys.argv, dict(os.environ, PYTHONHASHSEED="0"))
    {"make": make, "freeze": freeze}[sys.argv[1]]()

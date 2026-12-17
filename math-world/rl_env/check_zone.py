"""The RL zone, called as the trainer calls it: answers recomputed, same seed same problems, speed, overlap with the
tests before anything is blocked, pieces outside the menu. python3 check_zone.py [problems per level] [kind]"""
import collections, hashlib, json, pathlib, re, sys, time
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import menu as M
import recompute as R
import zone as Z

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
pieces, index, words = M.load(HERE.parent / "menu.json")
tests = {json.loads(l)["question"] for l in open(HERE.parent / "data/new_tests/all.jsonl")}
raw = (HERE / "blocked.bin").read_bytes()
blocked = {raw[i:i + 8] for i in range(0, len(raw), 8)}
key = lambda q: hashlib.sha256(q.encode()).digest()[:8]
assert all(key(q) in blocked for q in tests)
total, in_tests, outside, spelled = 0, 0, collections.Counter(), collections.Counter()
Z.generate("comparison__sort", 1, 10, 0)  # start the processes
for kind in sys.argv[2:] or Z.TRAIN_KINDS:
    assert set(Z.levels(kind)) == set(range(1, Z.LEVELS[kind] + 1))
    for level in Z.levels(kind):
        t = time.time()
        d = Z.generate(kind, level, N, seed=1, _block=False)
        t = time.time() - t
        qs = [x["question"] for x in d]
        wrong = sum(not R.right(kind, x["question"], x["answer"]) for x in d)
        in_tests += sum(q in tests for q in qs)
        total += len(qs)
        for x in d:
            for s in (x["question"], x["answer"]):
                outside.update(c for c in M.cut(s, kind, words) if c not in index)
                spelled.update(w for w, c in M.runs(s, kind) if c and w not in words)
        s = {}
        clean = Z.generate(kind, level, 500, seed=1, _stats=s)
        assert len(clean) == 500 and not any(key(x["question"]) in blocked for x in clean)
        assert clean == Z.generate(kind, level, 500, seed=1) != Z.generate(kind, level, 500, seed=2)
        size = (lambda x: len(re.findall(r"\d+", x["question"]))) if "arith" in kind else (
            (lambda x: x["answer"].count(",") + 1) if "sort" in kind else (lambda x: R.COUNT[re.search(r"(\w+) letters", x["question"]).group(1).lower()]))
        print(kind, level, "wrong", wrong, "| different", len(set(qs)), "of", N, "| DeepMind-test or our-test text",
              sum(key(q) in blocked for q in qs), "|", round(N / t), "a second |", "count", sorted({size(x) for x in d}), "|", qs[0], "->", d[0]["answer"], flush=True)
print("zone problems", total, "| exact text in our test set:", in_tests, "| outside the menu:", dict(outside), "| spelled by letters:", dict(spelled))

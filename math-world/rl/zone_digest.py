"""One fingerprint of the generator's problems, to check that two machines make the same ones (learn-ai experiment 4).
  python rl/zone_digest.py        # 500 problems at every level of every RL kind, seed 0
"""
import hashlib, json, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import problems as Pr  # noqa: E402

g, whole = Pr.Generator(), hashlib.sha256()
for kind in g.m.TRAIN_KINDS:
    for level in range(1, g.top(kind) + 1):
        h = hashlib.sha256(json.dumps([(d["question"], d["answer"]) for d in g.generate(kind, level, 500, 0)]).encode()).hexdigest()
        whole.update(h.encode())
        print(kind, level, h[:16])
print("all", whole.hexdigest())

"""Checks on the sampler, the advantages, pass@k and the level rule. Needs the 1M weights and DeepMind's files.
  env -u DYLD_LIBRARY_PATH .venv-train/bin/python rl/test_rl.py
"""
import itertools, pathlib, sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import grpo, problems as Pr, sample as Sa, score  # noqa: E402
import evaluate as Ev  # noqa: E402
from train import Split  # noqa: E402

dev = grpo.device()
net, _ = Ev.load(Pr.ROOT / "data/runs/maths-1m/final.pt", dev)

# 1. Greedy, against evaluate.py's, on prompts of mixed lengths: every reply the same.
split = Split(Pr.ROOT / "data/prepared/interpolate")
idx = np.random.default_rng(0).choice(split.n, 2000, replace=False)
old = Ev.greedy(net, split, idx, dev, 1)
qs = [split.question(int(i)).tolist() for i in idx]
P = [int(split.sep[i]) + 1 for i in idx]
prompts, golds = [q[:p] for q, p in zip(qs, P)], [q[p:] for q, p in zip(qs, P)]
new = Sa.sample(net, prompts, golds, 1, 0, dev)
same = sum(new["tokens"][j, 0, :new["length"][j, 0]].tolist() == old[j][2] for j in range(2000))
verdict = sum(bool(new["right"][j, 0]) == old[j][0] for j in range(2000))
print(f"greedy replies the same: {same}/2000, verdicts the same: {verdict}/2000, right {new['right'].mean():.3f}")
assert same >= 1998 and verdict >= 1998  # a near-tie may round the other way

# 2. The text route cuts like prepare.py's arrays.
cut = Pr.Cutter()
rows = Pr.read_set("interpolate")
order = [d["kind"] for d in rows]
assert order == [split.kinds[k] for k in split.kind]
assert all((lambda p: p["prompt"] + p["gold"] == split.question(i).tolist())(cut.problem(rows[i])) for i in idx[:500])

# 3. Sampling follows the model's own shares: the first piece's frequencies over many draws, with unequal prompts.
a, b = sorted(range(50), key=lambda j: len(prompts[j]))[::49]
gen = torch.Generator(device=dev); gen.manual_seed(1)
s = Sa.sample(net, [prompts[a], prompts[b]], [golds[a], golds[b]], 20000, 1.0, dev, gen=gen, batch=40000)
for r, j in enumerate((a, b)):
    want = net(torch.tensor([prompts[j]], device=dev))[0, -1].float().softmax(-1).detach().cpu().numpy()
    got = np.bincount(s["tokens"][r, :, 0], minlength=354) / 20000
    print(f"first piece, prompt of {len(prompts[j])}: largest gap in share {np.abs(want - got).max():.4f}")
    assert np.abs(want - got).max() < 0.02

# 3b. Stopping each batch at its longest right answer changes no verdict.
some = [int(j) for j in np.random.default_rng(1).choice(2000, 300, replace=False)]
runs = []
for tight in (False, True):
    gen = torch.Generator(device=dev); gen.manual_seed(2)
    runs.append(Sa.sample(net, [prompts[j] for j in some], [golds[j] for j in some], 1, 0, dev, gen=gen, tight=tight)["right"])
assert (runs[0] == runs[1]).all() and 0 < runs[0].mean() < 1

# 4. Log shares in training (padded right) equal those of the question read alone.
rows2 = [(prompts[a], golds[a]), (prompts[b], golds[b])]
x, y, on = grpo.stack(rows2, dev)
assert on.sum(1).tolist() == [len(golds[a]), len(golds[b])]
with torch.no_grad():
    lp = grpo.shares(net, x, 1.0, False).gather(-1, y[..., None])[..., 0]
    for r, (p, g) in enumerate(rows2):
        one = net(torch.tensor([p + g[:-1]], device=dev))[0, len(p) - 1:].float().log_softmax(-1)
        one = one.gather(-1, torch.tensor(g, device=dev)[:, None])[:, 0]
        assert (lp[r][on[r] > 0] - one).abs().max() < 1e-3

# 4b. The cache's memory is what was asked for, and no training pass holds more places than allowed.
room = Sa.Room()
room.views(net.c, 8, 50, torch.bfloat16, "cpu", budget=int(1e8 / (net.c.n_layer * 2 * 2)))
assert abs(sum(t.nbytes for pair in room.strips for t in pair) - 1e8) < 100
lens = np.random.default_rng(0).integers(10, 120, 3000)
parts = list(grpo.by_length(lens, np.arange(3000), 20000))
assert sorted(np.concatenate([p for p, _ in parts]).tolist()) == list(range(3000))
assert all(len(p) * T <= 20000 and lens[p].max() <= T for p, T in parts)
cuts = list(Sa.chunks(lens, lens // 5, 16, net.c, 48, 4096, 0.5, 2))
assert sorted(np.concatenate(cuts).tolist()) == list(range(3000))
assert all(len(j) * 16 * (lens[j].max() + 48) * net.c.n_layer * 2 * net.c.d * 2 <= 0.5e9 and len(j) * 16 <= 4096 for j in cuts)
cuts = list(Sa.chunks(lens, lens // 5, 1, net.c, 100, 20480, 40, 4))  # first tries: many prompts, one attempt each
assert sorted(np.concatenate(cuts).tolist()) == list(range(3000))
assert all(Sa.even_rows(len(j)) * Sa.even_length(int(lens[j].max())) <= Sa.READ_PLACES for j in cuts) and len(cuts) > 1

# 5. Advantages: mean 0 and spread 1 in kept groups; all-right and all-wrong groups skipped.
R = np.array([[1, 1, 1, 1], [0, 0, 0, 0], [1, 0, 0, 0]], bool)
adv, use = grpo.advantages(R)
assert use.tolist() == [False, False, True] and abs(adv[2].mean()) < 1e-12 and abs(adv[2].std() - 1) < 1e-12 and not adv[:2].any()

# 6. pass@k equals the average over every choice of k.
for c in range(7):
    v = [1] * c + [0] * (6 - c)
    assert abs(score.pass_at(c, 6, 3) - np.mean([max(t) for t in itertools.combinations(v, 3)])) < 1e-12

# 7. Levels: up above the band, down below it, still inside it, stale batches ignored; held-out kinds refused.
L = Pr.Levels(["k"], lambda k: 3, need=4)
L.update("k", 1, [0.9] * 4); assert L.level["k"] == 2
L.update("k", 1, [0.9] * 4); assert L.level["k"] == 2
L.update("k", 2, [0.5] * 4); assert L.level["k"] == 2
L.update("k", 2, [0.1] * 4); assert L.level["k"] == 1
try:
    Pr.Feed(Pr.StandIn(), L, ["k"], 4, 0, held_out=["k"]); raise AssertionError("held-out kind let through")
except SystemExit:
    pass
two, three = ["a", "b"], ["c", "d", "e"]
assert Pr.split(two + three, 1024) == {k: 205 for k in two + three}
assert Pr.split(two + three, 1024, {k: 0.1 for k in three}) == {"a": 358, "b": 358, "c": 102, "d": 102, "e": 102}
for wrong in ({"a": 1.2}, {"x": 0.1}, {k: 0.1 for k in two + three}):
    try:
        Pr.split(two + three, 1024, wrong); raise AssertionError(f"bad shares let through: {wrong}")
    except SystemExit:
        pass
assert Pr.is_held_out("comparison__closest_more", Pr.HELD_OUT) and not Pr.is_held_out("comparison__sort", Pr.HELD_OUT)
print("all checks passed")

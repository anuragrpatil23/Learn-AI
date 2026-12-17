"""First try and best of k tries, per kind, for one or more models (learn-ai experiment 4).

pass@1 is the greedy answer. pass@k is the chance that at least one of k sampled answers is right, for k = 1, 4, 16, 64,
all from the same --samples answers: with c of n right, 1 - C(n-c, k) / C(n, k), which is the average over every way of
choosing k of the n. Comparing the RL model's pass@1 with the starting model's pass@k tells sharpening (RL makes the first
try as good as the starting model's best of k) from new skill (questions the starting model never gets in 64 tries).

  python rl/score.py --models start=data/runs/maths-30m/final.pt rl=<out>/final.pt \
      --sets interpolate extrapolate rl_env/test.jsonl --out <dir> [--per-kind 200] [--kinds a,b]

A set can be narrowed: name@group:count:samples, with group `rl` (the kinds RL trains on and their extrapolation forms),
`held` (the held-out kinds and all their forms) or `all`, count questions per kind (empty: as --per-kind), and samples
answers per question (empty: as --samples; 0: the first try only), e.g. interpolate@rl:2000 or extrapolate@held:2000:0.

A model given as name=counts-<model>.jsonl is not run: its answers are read from an earlier job's file, which must hold
the same questions in the same order (same sets, seed and counts).

Writes scores.json (tables) and counts-<model>.jsonl (per question: first try, whether it is right, samples right), so
models can be compared question by question, and examples-<model>.json (10 first tries per set, drawn at random).
"""
import argparse, collections, json, pathlib, sys, time
from math import comb

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import problems as Pr  # noqa: E402
import sample as Sa  # noqa: E402
from evaluate import load  # noqa: E402

KS = (1, 4, 16, 64)
RL_KINDS = {"arithmetic__add_sub_multiple", "arithmetic__mul_div_multiple", "comparison__sort", "probability__swr_p_level_set",
            "probability__swr_p_sequence", "arithmetic__add_sub_multiple_longer", "arithmetic__mul_div_multiple_longer",
            "comparison__sort_more", "probability__swr_p_level_set_more_samples", "probability__swr_p_sequence_more_samples"}


def narrowed(name):
    """name@group:count:samples -> the set's name, a test for its kinds, questions per kind and samples (None: the default)."""
    name, _, rest = name.partition("@")
    group, count, samples = (rest.split(":") + ["", ""])[:3]
    tests = {"": lambda k: True, "all": lambda k: True, "rl": lambda k: k in RL_KINDS, "held": lambda k: Pr.is_held_out(k, Pr.HELD_OUT)}
    if group not in tests:
        raise SystemExit(f"unknown group of kinds: {group}")
    return name, tests[group], int(count) if count else None, int(samples) if samples else None


def pass_at(c, n, k):
    return 1 - comb(n - c, k) / comb(n, k)


def choose(rows, per_kind, kinds, seed):
    by = collections.defaultdict(list)
    for i, d in enumerate(rows):
        if kinds(d["kind"]):
            by[d["kind"]].append(i)
    out = []
    for k in sorted(by):
        js = by[k]
        if per_kind and len(js) > per_kind:
            js = sorted(np.random.default_rng([seed, len(js)]).choice(js, per_kind, replace=False).tolist())
        out += js
    return out


def table(recs, n):
    by = collections.defaultdict(list)
    for r in recs:
        by[r["kind"]].append(r)
    ks = [k for k in KS if k <= n]
    if recs:
        by["all_questions"] = recs  # every question counts the same; all_kinds is the mean over the kinds' own shares
    out = {}
    for kind, rs in sorted(by.items()):
        out[kind] = {"n": len(rs), "greedy": float(np.mean([r["greedy"] for r in rs])),
                     **{f"pass@{k}": float(np.mean([pass_at(r["right"], n, k) for r in rs])) for k in ks}}
    if out:
        whole = out.pop("all_questions")
        out["all_kinds"] = {"n": whole["n"], **{m: float(np.mean([v[m] for v in out.values()])) for m in ["greedy"] + [f"pass@{k}" for k in ks]}}
        out["all_questions"] = whole
    return out


def against(first, other, n):
    """Question by question: what the other model's first try gets that the first model did not, and the other way round.
    With no samples only gained and lost mean anything, so only those are given."""
    out = {}
    for kind in sorted({r["kind"] for r in first}) + ["all"]:
        pair = [(f, o) for f, o in zip(first, other) if kind in ("all", f["kind"])]
        out[kind] = dict(n=len(pair), gained=sum(o["greedy"] and not f["greedy"] for f, o in pair),
                         lost=sum(f["greedy"] and not o["greedy"] for f, o in pair))
        if n:
            never = lambda r: r["right"] == 0 and not r["greedy"]  # not in n samples nor on the first try
            out[kind].update(new=sum(o["greedy"] and never(f) for f, o in pair),    # right on the first try, where the first model never was
                             gone=sum(f["greedy"] and never(o) for f, o in pair),   # the reverse: how much of `new` is luck
                             new_in_any=sum(never(f) and not never(o) for f, o in pair),
                             gone_in_any=sum(never(o) and not never(f) for f, o in pair),
                             first_never=sum(never(f) for f, _ in pair), other_never=sum(never(o) for _, o in pair))
    return out


def compare(res, kept, name, label, recs, n):
    """Set this model's answers beside each earlier model's."""
    before = kept.setdefault(name, {})
    for i, (other, theirs) in enumerate(before.items()):
        pair = against(theirs, recs, n)
        res["against"][f"{other} -> {label}"] = pair
        if i == 0:
            res["against_first"][label] = pair
    before[label] = recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=path, the starting model first")
    ap.add_argument("--sets", nargs="+", default=["interpolate", "extrapolate"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-kind", type=int, default=0, help="questions per kind (0: all)")
    ap.add_argument("--kinds", default="", help="comma-separated; empty: all")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=20480)
    ap.add_argument("--cache-gb", type=float, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wait", default="", help="a file that has to be there before the GPU is used: lets the questions be read while "
                    "another program still has the GPU")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cut, kinds = Pr.Cutter(), set(k for k in a.kinds.split(",") if k)
    result = dict(settings=vars(a), sets={})
    sets = {}
    for name in a.sets:
        source, group, count, samples = narrowed(name)
        rows = Pr.read_set(source)
        idx = choose(rows, a.per_kind if count is None else count, lambda k: group(k) and (not kinds or k in kinds), a.seed)
        ps = [(i, cut.problem(rows[i])) for i in idx]
        sets[name] = [(i, p) for i, p in ps if p is not None]
        unread = len(ps) - len(sets[name])  # counted, not scored: a character the model has no piece for
        result["sets"][name] = dict(questions=len(sets[name]), not_on_menu=unread, samples=a.samples if samples is None else samples, models={}, against_first={}, against={})
        if not sets[name]:
            raise SystemExit(f"{name}: no questions to score")
    kept = {}  # every model's answers so far, by set
    for m, (label, path) in enumerate(x.split("=", 1) for x in a.models):
        known = None
        if path.endswith(".jsonl"):
            known = collections.defaultdict(list)
            for line in open(path):
                r = json.loads(line)
                known[r["set"]].append(r)
            net, state = None, {"read_from": path}
        else:
            while a.wait and not pathlib.Path(a.wait).exists():
                time.sleep(0.5)
            net, state = load(path, dev)
        examples = {}
        with open(out / f"counts-{label}.jsonl", "w") as f:
            for name, ps in sets.items():
                t = time.time()
                prompts, golds = [p["prompt"] for _, p in ps], [p["gold"] for _, p in ps]
                if known is not None:
                    recs, n = known[name], result["sets"][name]["samples"]
                    if [r["i"] for r in recs] != [i for i, _ in ps]:
                        raise SystemExit(f"{path}: not the same questions for {name}")
                    res = result["sets"][name]
                    res["models"][label] = dict(path=path, trained=state, seconds=0.0, table=table(recs, n))
                    compare(res, kept, name, label, recs, n)
                    continue
                g = Sa.sample(net, prompts, golds, 1, 0, dev, batch=a.batch, cache_gb=a.cache_gb)
                n = result["sets"][name]["samples"]
                gen = torch.Generator(device=dev)
                gen.manual_seed(a.seed)
                s = None if n == 0 else Sa.sample(net, prompts, golds, n, a.temperature, dev, batch=a.batch, cache_gb=a.cache_gb, gen=gen, tight=True)
                recs = [dict(set=name, i=i, kind=p["kind"], greedy=bool(g["right"][j, 0]), right=0 if n == 0 else int(s["right"][j].sum()),
                             reply="".join(cut.pieces[t] for t in g["tokens"][j, 0, :g["length"][j, 0]]).replace("<end>", ""))
                        for j, (i, p) in enumerate(ps)]
                for r in recs:
                    f.write(json.dumps(r) + "\n")
                shown = np.random.default_rng([a.seed, len(ps)]).choice(len(ps), min(10, len(ps)), replace=False)
                examples[name] = [dict(kind=ps[j][1]["kind"], question=ps[j][1]["question"], answer=ps[j][1]["answer"],
                                       reply=recs[j]["reply"], right=recs[j]["greedy"], samples_right=recs[j]["right"], samples=n)
                                  for j in shown]
                (out / f"examples-{label}.json").write_text(json.dumps(examples, indent=1))
                res = result["sets"][name]
                res["models"][label] = dict(path=path, trained=state, seconds=round(time.time() - t, 1),
                                            never_ended=int(g["stopped"].sum()), table=table(recs, n))
                compare(res, kept, name, label, recs, n)
                (out / "scores.json").write_text(json.dumps(result, indent=1))  # after each set, so a stopped job keeps what it did
                print(f"{label} {name}: {len(ps)} questions, {res['models'][label]['seconds']} s", flush=True)
        del net
    for name, r in result["sets"].items():
        print(f"\n{name}: {r['questions']} questions, {r['not_on_menu']} with a character not on the menu")
        for kind in next(iter(r["models"].values()))["table"]:
            for label, mr in r["models"].items():
                row = mr["table"][kind]
                print(f"  {kind[:44]:44s} {label:8s} n {row['n']:6d}  " +
                      "  ".join(f"{c} {v:.3f}" for c, v in row.items() if c != "n"))
        for pair, ag in r["against"].items():
            print(f"  {pair}, first tries:", ag["all"])


if __name__ == "__main__":
    main()

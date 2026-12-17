"""First try and best of k tries, per kind, for one or more models (learn-ai experiment 4).

pass@1 is the greedy answer. pass@k is the chance that at least one of k sampled answers is right, for k = 1, 4, 16, 64,
all from the same --samples answers: with c of n right, 1 - C(n-c, k) / C(n, k), which is the average over every way of
choosing k of the n. Comparing the RL model's pass@1 with the starting model's pass@k tells sharpening (RL makes the first
try as good as the starting model's best of k) from new skill (questions the starting model never gets in 64 tries).

  python rl/score.py --models start=data/runs/maths-30m/final.pt rl=<out>/final.pt \
      --sets interpolate extrapolate rl_env/test.jsonl --out <dir> [--per-kind 200] [--kinds a,b]

A set can be narrowed: name@group:count, with group `rl` (the kinds RL trains on and their extrapolation forms) or `all`, and
count questions per kind, e.g. interpolate@rl:2000.

Writes scores.json (tables) and counts-<model>.jsonl (per question: greedy right, samples right), so models can be
compared question by question.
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
    """name@group:count -> the set's name, its kinds (None: all) and questions per kind (None: as --per-kind says)."""
    name, _, rest = name.partition("@")
    group, _, count = rest.partition(":")
    if group not in ("", "all", "rl"):
        raise SystemExit(f"unknown group of kinds: {group}")
    return name, RL_KINDS if group == "rl" else None, int(count) if count else None


def pass_at(c, n, k):
    return 1 - comb(n - c, k) / comb(n, k)


def choose(rows, per_kind, kinds, seed):
    by = collections.defaultdict(list)
    for i, d in enumerate(rows):
        if not kinds or d["kind"] in kinds:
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
    out = {}
    for kind, rs in sorted(by.items()):
        out[kind] = {"n": len(rs), "greedy": float(np.mean([r["greedy"] for r in rs])),
                     **{f"pass@{k}": float(np.mean([pass_at(r["right"], n, k) for r in rs])) for k in ks}}
    if out:
        out["all_kinds"] = {"n": sum(v["n"] for v in out.values()),
                            **{m: float(np.mean([v[m] for v in out.values()])) for m in ["greedy"] + [f"pass@{k}" for k in ks]}}
    return out


def against(first, other, n):
    """Question by question: what the other model's first try gets that the first model did not."""
    out = {}
    for kind in sorted({r["kind"] for r in first}) + ["all"]:
        pair = [(f, o) for f, o in zip(first, other) if kind in ("all", f["kind"])]
        out[kind] = dict(n=len(pair), gained=sum(o["greedy"] and not f["greedy"] for f, o in pair),
                         lost=sum(f["greedy"] and not o["greedy"] for f, o in pair),
                         # right on the first try now, where the first model was never right in n samples or greedily
                         new=sum(o["greedy"] and not f["greedy"] and f["right"] == 0 for f, o in pair),
                         # the same the other way round, and for best of n on both sides: how much of `new` is luck
                         gone=sum(f["greedy"] and not o["greedy"] and o["right"] == 0 for f, o in pair),
                         new_in_any=sum((o["greedy"] or o["right"] > 0) and not f["greedy"] and f["right"] == 0 for f, o in pair),
                         gone_in_any=sum((f["greedy"] or f["right"] > 0) and not o["greedy"] and o["right"] == 0 for f, o in pair),
                         first_never=sum(f["right"] == 0 and not f["greedy"] for f, o in pair))
    return out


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
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cut, kinds = Pr.Cutter(), set(k for k in a.kinds.split(",") if k)
    result = dict(settings=vars(a), sets={})
    sets = {}
    for name in a.sets:
        source, group, count = narrowed(name)
        rows = Pr.read_set(source)
        idx = choose(rows, a.per_kind if count is None else count, (group & kinds if kinds else group) if group else kinds, a.seed)
        ps = [(i, cut.problem(rows[i])) for i in idx]
        sets[name] = [(i, p) for i, p in ps if p is not None]
        unread = len(ps) - len(sets[name])  # counted, not scored: a character the model has no piece for
        result["sets"][name] = dict(questions=len(sets[name]), not_on_menu=unread, models={}, against_first={})
        if not sets[name]:
            raise SystemExit(f"{name}: no questions to score")
    first = {}
    for m, (label, path) in enumerate(x.split("=", 1) for x in a.models):
        net, state = load(path, dev)
        with open(out / f"counts-{label}.jsonl", "w") as f:
            for name, ps in sets.items():
                t = time.time()
                prompts, golds = [p["prompt"] for _, p in ps], [p["gold"] for _, p in ps]
                g = Sa.sample(net, prompts, golds, 1, 0, dev, batch=a.batch, cache_gb=a.cache_gb)
                gen = torch.Generator(device=dev)
                gen.manual_seed(a.seed)
                s = Sa.sample(net, prompts, golds, a.samples, a.temperature, dev, batch=a.batch, cache_gb=a.cache_gb, gen=gen, tight=True)
                recs = [dict(set=name, i=i, kind=p["kind"], greedy=bool(g["right"][j, 0]), right=int(s["right"][j].sum()))
                        for j, (i, p) in enumerate(ps)]
                for r in recs:
                    f.write(json.dumps(r) + "\n")
                res = result["sets"][name]
                res["models"][label] = dict(path=path, trained=state, seconds=round(time.time() - t, 1),
                                            never_ended=int(g["stopped"].sum()), table=table(recs, a.samples))
                if m == 0:
                    first[name] = recs
                else:
                    res["against_first"][label] = against(first[name], recs, a.samples)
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
        for label, ag in r["against_first"].items():
            print(f"  {label} first try against the first model:", ag["all"])


if __name__ == "__main__":
    main()

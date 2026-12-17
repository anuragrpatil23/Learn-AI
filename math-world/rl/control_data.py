"""The problems an RL run trained on, made again for ordinary training (learn-ai experiment 4, the control).

Reads the RL job's config.json and rl_log.jsonl: the same seeds, mix and exclusions, and at each step the level each kind
had in the run. So every problem is the run's own, once, in the run's order (shuffled within a step, so a batch mixes the
kinds). Written as prepare.py writes a split (<out>/train), so train.py's own packing reads it. Also check.jsonl: fresh
problems at each kind's top level, none of them trained on, to choose a learning rate without touching a test set.

  python rl/control_data.py <RL job's folder> <out> [--steps N] [--processes 16]
"""
import argparse, collections, hashlib, json, multiprocessing as mp, os, pathlib, sys, time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import problems as Pr  # noqa: E402

_feed = None


def build(c):
    source = Pr.Generator(c["source"])
    kinds = list(source.m.TRAIN_KINDS)
    exclude = {d["question"] for n in ["interpolate", "extrapolate"] + [x for x in c["exclude"].split(",") if x] for d in Pr.read_set(n)}
    return Pr.Feed(source, Pr.Levels(kinds, source.top), kinds, c["problems"], c["seed"], exclude,
                   shares={x.split(":")[0]: float(x.split(":")[1]) for x in c["shares"].split(",") if x})


def _start(c):
    global _feed
    os.environ["ZONE_WORKERS"] = "1"
    _feed = build(c)


def _step(args):
    step, level, seed = args
    probs = _feed._make(step, level)
    order = np.random.default_rng([seed, step]).permutation(len(probs))
    return [(probs[i]["kind"], probs[i]["level"], probs[i]["question"], probs[i]["prompt"], probs[i]["gold"]) for i in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--steps", type=int, default=0, help="only the first N steps (tests)")
    ap.add_argument("--processes", type=int, default=16)
    ap.add_argument("--exclude", default=None, help="in place of the run's own list, where its paths differ (tests)")
    ap.add_argument("--check", type=int, default=1000, help="fresh problems per kind")
    a = ap.parse_args()
    c = json.loads((a.run / "config.json").read_text())
    if a.exclude is not None:
        c["exclude"] = a.exclude
    log = [json.loads(line) for line in (a.run / "rl_log.jsonl").read_text().splitlines()]
    log = log[:a.steps] if a.steps else log
    assert [r["step"] for r in log] == list(range(1, len(log) + 1))
    d = a.out / "train"
    d.mkdir(parents=True, exist_ok=True)
    t, jobs = time.time(), [(i, {k: v["level"] for k, v in r["kinds"].items()}, c["seed"]) for i, r in enumerate(log)]
    kinds = sorted(log[0]["kinds"])
    lens, seps, kind, levels, seen = [], [], [], collections.Counter(), set()
    with mp.get_context("spawn").Pool(a.processes, _start, (c,)) as pool, open(d / "tokens.bin", "wb") as f:
        for i, rows in enumerate(pool.imap(_step, jobs)):
            want = {k: v["problems"] for k, v in log[i]["kinds"].items()}
            assert dict(collections.Counter(r[0] for r in rows)) == want, f"step {i + 1}: not the run's problems"
            for k, level, q, prompt, gold in rows:
                np.array(prompt + gold, np.uint16).tofile(f)
                lens.append(len(prompt) + len(gold))
                seps.append(len(prompt) - 1)
                kind.append(kinds.index(k))
                levels[f"{k} {level}"] += 1
                seen.add(q)
            if (i + 1) % 50 == 0:
                print(i + 1, "steps", round(time.time() - t), "s", flush=True)
    np.save(d / "offsets.npy", np.concatenate([[0], np.cumsum(np.array(lens, np.int64))]))
    np.save(d / "sep.npy", np.array(seps, np.int16))
    np.save(d / "kind.npy", np.array(kind, np.uint8))
    (d / "kinds.json").write_text(json.dumps(kinds, indent=0))
    feed, check, left = build(dict(c, seed=c["seed"] + 1_000_003)), [], 0
    top = {k: feed.source.top(k) for k in kinds}
    for k in kinds:
        fresh = {}
        for tries in range(20):
            for p in feed.source.generate(k, top[k], 2 * a.check, 900_000 + tries):
                if p["question"] in seen or p["question"] in feed.exclude:
                    left += 1
                else:
                    fresh.setdefault(p["question"], dict(question=p["question"], answer=p["answer"], kind=k))
            if len(fresh) >= a.check:
                break
        check += list(fresh.values())[:a.check]
    (a.out / "check.jsonl").write_text("".join(json.dumps(p) + "\n" for p in check))
    report = dict(steps=len(log), questions=len(lens), different_questions=len(seen), pieces=int(sum(lens)), levels=dict(sorted(levels.items())),
                  check=dict(collections.Counter(p["kind"] for p in check)), check_left_out=left, seconds=round(time.time() - t),
                  sha256={p.relative_to(a.out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(d.iterdir()) + [a.out / "check.jsonl"]})
    (a.out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

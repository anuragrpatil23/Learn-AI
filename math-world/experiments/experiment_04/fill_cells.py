"""Make the runs of experiment 4's tables and write their counts (learn-ai experiment 4).

  PYTHONPATH=<labbook checkout> python3 math-world/experiments/experiment_04/fill_cells.py reachable <training job's folder>
  PYTHONPATH=<labbook checkout> python3 math-world/experiments/experiment_04/fill_cells.py scores <scoring job's folder> [--dry]

Every run reads the one job its numbers come from. A cell that already has a run is left as it is.
"""
import json
import pathlib
import subprocess
import sys

import labbook

HERE = pathlib.Path(__file__).resolve().parent
START, RL, CONTROL = "mdl-a1161c", "mdl-857d0c", "mdl-8f543f"
KINDS = {"add_sub_multiple": "arithmetic__add_sub_multiple", "mul_div_multiple": "arithmetic__mul_div_multiple", "sort": "comparison__sort",
         "swr_p_level_set": "probability__swr_p_level_set", "swr_p_sequence": "probability__swr_p_sequence"}
# The 30M start at each kind's top level, temperature 1: 120 problems of 16 attempts (w-learn-ai-bceb77-rl, 2026-12-17,
# before the generator was finished; experiments/experiment_04/notes.md).
START_RATE = {"add_sub_multiple": 19, "mul_div_multiple": 62, "sort": 91, "swr_p_level_set": 94, "swr_p_sequence": 94}
SIZE = "5,000 questions per kind from DeepMind's two sets (10,000 exist), every question of the others"


def cell(sub_goal, dims, job, why, measure, counts, dry):
    """One run: made, pointed at the job, and given its counts."""
    print(sub_goal, dims, counts)
    if dry:
        return
    for p in (HERE / "runs").glob("*/run.json"):
        r = json.loads(p.read_text())
        if r["sub_goal"] == sub_goal and r.get("tag") != "discarded" and all(r["dimensions"].get(k) == v for k, v in dims.items()):
            print("  has a run already:", r["id"])
            return
    args = [sys.executable, "-m", "labbook.cli", "run", "new", str(HERE), "--sub-goal", sub_goal]
    for k, v in dims.items():
        args += ["--dim", f"{k}={v}"]
    made = subprocess.run(args + ["--reads", job, "--why", why], capture_output=True, text=True, check=False)
    ids = [w for w in made.stdout.split() if w.startswith("run-")]
    if made.returncode or not ids:
        sys.exit(made.stdout + made.stderr)
    run = next(p for p in (HERE / "runs").iterdir() if p.name.startswith(ids[0]))
    labbook.write_counts(str(run), measure, counts, script=__file__)
    print("  ", ids[0])


def reachable(folder, dry):
    log = [json.loads(line) for line in (folder / "rl_log.jsonl").read_text().splitlines()]
    job = json.loads((folder / "run.json").read_text())["id"]
    last = max(1, len(log) // 100)
    for name, kind in KINDS.items():
        rows = [r["kinds"][kind] for r in log]
        levels = [r["level"] for r in rows]
        reached = max(v for v in set(levels) if levels.count(v) >= 0.05 * len(levels))
        assert all(v == reached for v in levels[-last:])
        counts = dict(start_rate=START_RATE[name], end_rate=round(100 * sum(r["right"] for r in rows[-last:]) / last, 2),
                      level_reached=reached, groups=sum(r["problems"] for r in rows),
                      all_wrong=sum(r["all_wrong"] for r in rows), all_right=sum(r["all_right"] for r in rows))
        cell("sg-1ce23c", {"rl_kind": name, "model": RL}, job,
             f"{name} during the 400-step RL run. The start rate is rough: 120 problems at level {reached}, 16 attempts each, "
             "measured before the generator was finished",
             "attempts right before and at the end of RL at the level reached, and groups skipped", counts, dry)


def scores(folder, dry):
    sets = json.loads((folder / "scores.json").read_text())["sets"]
    job = json.loads((folder / "run.json").read_text())["id"]

    def named(start):
        hits = [s for n, s in sets.items() if n.rsplit("/", 1)[-1].startswith(start)]
        assert len(hits) == 1, (start, list(sets))
        return hits[0]

    rl = {"in_range": named("interpolate@rl"), "dm_extrapolate": named("extrapolate@rl"), "further_out": named("further_out.jsonl@rl")}
    held = {"in_range": named("interpolate@held"), "dm_extrapolate": named("extrapolate@held"),
            "further_out": named("held_out_extrapolate.jsonl")}
    outside = {"math_easy": named("math_easy"), "svamp": named("svamp.jsonl"), "svamp_bare": named("svamp_bare")}
    here = rl["in_range"]["models"]
    # a model whose answers were only read from an earlier job has its cells from that job
    for model, label in [(m, x) for m, x in ((START, "start"), (RL, "rl"), (CONTROL, "control"))
                         if x in here and "read_from" not in here[x]["trained"]]:
        for zone, s in rl.items():
            t = s["models"][label]["table"]
            kinds = [k for k in t if not k.startswith("all_")]
            assert len(kinds) == 5, kinds
            for group in ("chaining", "probability"):
                part = [t[k] for k in kinds if k.startswith("probability__") == (group == "probability")]
                cell("sg-aeec08", {"model": model, "zone": zone, "kind_group": group}, job,
                     f"first try, {len(part)} kinds. {SIZE}", "first tries that match the whole answer, the mean over the kinds' own shares",
                     dict(questions=sum(p["n"] for p in part), accuracy=round(100 * sum(p["greedy"] for p in part) / len(part), 2)), dry)
            assert s["samples"] == 64
            for k in (1, 4, 16, 64):
                cell("sg-6e1941", {"model": model, "zone": zone, "tries": f"best_of_{k}"}, job,
                     f"best of {k}, from 64 samples at temperature 1, the five RL kinds. {SIZE}",
                     "questions with at least one exact match among k tries",
                     dict(questions=t["all_questions"]["n"], best_of_k=round(100 * t["all_questions"][f"pass@{k}"], 2)), dry)
        for zone, s in held.items():
            t = s["models"][label]["table"]
            cell("sg-ea7263", {"model": model, "zone": zone, "kind_group": "held_out"}, job,
                 f"first try, {len(t) - 2} held-out kinds. {SIZE}", "first tries that match the whole answer, the mean over the kinds' own shares",
                 dict(questions=t["all_kinds"]["n"], accuracy=round(100 * t["all_kinds"]["greedy"], 2)), dry)
        for name, s in outside.items() if model != CONTROL else ():  # that table has no row for the control
            t = s["models"][label]["table"]["all_questions"]
            cell("sg-ab72a5", {"model": model, "outside": name}, job, "first try, every question of the dataset",
                 "first tries that match the whole answer", dict(questions=t["n"], accuracy=round(100 * t["greedy"], 2)), dry)


if __name__ == "__main__":
    {"reachable": reachable, "scores": scores}[sys.argv[1]](pathlib.Path(sys.argv[2]), "--dry" in sys.argv)

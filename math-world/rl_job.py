"""The RL job labbook runs for learn-ai experiment 4 (python -m rl_job): one call of rl/grpo.py.

labbook hands the request's settings over as environment variables; this turns them into grpo.py's flags, samples the
GPU while it runs, copies the log and examples into the job's folder and writes run.json.

Settings (KEY=value on labbook request):
  CKPT   the starting weights (required)
  OUT    where checkpoints and the log go; default /sc/arion/scratch/$USER/learn-ai/runs/<this job's folder name>.
         A job given an earlier job's OUT resumes it.
  EXCLUDE  jsonl test sets never trained on; default data/new_tests/all.jsonl (the job stops if it is missing)
  the rest: grpo.py's flags in capitals, such as KINDS LR STEPS MINUTES PROBLEMS CACHE_GB. A list is written with +, as
         a comma would split LSF's own list of settings. SOURCE defaults to zone (the fixed generator), KINDS to all.
  BENCH  1: run rl/bench.py (where a step's time goes) with the same flags, instead of training
  ZONE_WORKERS is read by the generator itself.
"""
import json
import os
import pathlib
import shutil
import statistics
import subprocess
import sys
import threading
import time

from labbook import Run

from job import sample_gpus
from score_job import sha256

HERE = pathlib.Path(__file__).resolve().parent
KEYS = ("CKPT KINDS HELD_OUT SOURCE EXCLUDE STEPS MINUTES PROBLEMS SHARES K TEMPERATURE MAX_ANSWER LR WARM_STEPS WEIGHT_DECAY KL "
        "CLIP EPOCHS MINIBATCH MICRO_PLACES PROFILE_STEP MAX_GRAD START_LEVEL LOW HIGH NEED HOLD_LEVELS SAMPLE_BATCH CACHE_GB CKPT_STEPS SEED").split()
DEFAULTS = {"SOURCE": "zone", "KINDS": "all", "EXCLUDE": "data/new_tests/all.jsonl"}


def med(values):
    return round(statistics.median(values), 3) if values else None


def read_log(log):
    """What the log says, in the words of the experiment's 'reachable' grid, plus speed, KL and slope size."""
    if not log:
        return {}
    tenth = max(1, len(log) // 10)
    late = log[-max(1, len(log) // 3):]  # the levels have moved up by then, so this is nearer a long run's speed
    kinds = {}
    for k in log[0]["kinds"]:
        rows = [r["kinds"][k] for r in log]
        n = sum(r["problems"] for r in rows)
        held = [r["level"] for r in rows]
        kinds[k] = dict(start_rate=rows[0]["right"], reward_by_tenth=[round(statistics.mean(r["right"] for r in rows[i:i + tenth]), 4)
                                                                     for i in range(0, len(rows), tenth)],
                        level_by_tenth=[held[i] for i in range(0, len(held), tenth)], level_end=held[-1],
                        level_reached=max(l for l in set(held) if held.count(l) >= 0.05 * len(held)), groups=n,
                        all_right=sum(r["all_right"] for r in rows), all_wrong=sum(r["all_wrong"] for r in rows),
                        skipped_share_last_third=round(sum(r["kinds"][k]["all_right"] + r["kinds"][k]["all_wrong"] for r in late)
                                                       / sum(r["kinds"][k]["problems"] for r in late), 3))
    total = [r["wait_s"] + r["sample_s"] + r["update_s"] for r in late]
    trained = [r for r in log if "kl_start" in r]
    every = max(1, len(trained) // 20)
    return dict(steps=log[-1]["step"], reward_first=log[0]["reward"], reward_last=log[-1]["reward"], kinds=kinds,
                seconds_per_step_last_third=dict(wait=med([r["wait_s"] for r in late]), sample=med([r["sample_s"] for r in late]),
                                                 update=med([r["update_s"] for r in late]), all=med(total)),
                hours_per_1000_steps=round(statistics.mean(total) * 1000 / 3600, 3),
                kept_last_third=round(statistics.mean(r["kept"] for r in late), 1),
                kl_start=[r["kl_start"] for r in trained[::every]], slope=[r["grad_norm"] for r in trained[::every]],
                slope_most=max((r["grad_norm"] for r in trained), default=None),
                clipped_most=max((r["clipped"] for r in trained), default=None),
                never_ended=sum(r["never_ended"] for r in log), dropped=log[-1]["dropped"])


def main():
    settings = {k: os.environ[k] for k in KEYS + ["OUT", "ZONE_WORKERS", "BENCH"] if os.environ.get(k)}
    if "CKPT" not in settings:
        sys.exit("rl_job: CKPT is required (the weights RL starts from)")
    use = {**DEFAULTS, **settings}
    run = Run("exp-bceb77", settings=settings)
    run_dir = pathlib.Path(run.dir)
    scratch = pathlib.Path("/sc/arion/scratch") / os.environ.get("USER", "patila06") / "learn-ai"
    out = pathlib.Path(settings.get("OUT") or scratch / "runs" / run_dir.name)
    bench = settings.get("BENCH") == "1"
    args = [sys.executable, str(HERE / "rl" / ("bench.py" if bench else "grpo.py")), "--out", str(out)]
    for key in KEYS:
        if key in use:
            args += ["--" + key.lower().replace("_", "-"), use[key].replace("+", ",")]
    print("rl_job:", " ".join(args), flush=True)
    start = {"path": settings["CKPT"], "size": os.path.getsize(settings["CKPT"])}
    hasher = threading.Thread(target=lambda: start.update(sha256=sha256(settings["CKPT"])))
    hasher.start()
    peak, names, busy, stop = {}, {}, {}, threading.Event()
    sampler = threading.Thread(target=sample_gpus, args=(peak, names, stop, busy, run_dir / "gpu-busy-live.json"), daemon=True)
    sampler.start()
    began = time.time()
    code = subprocess.call(args, cwd=HERE)
    stop.set()
    sampler.join(timeout=30)
    hasher.join()
    for name in ("rl_log.jsonl", "config.json", "examples_first.json", "examples.json", "profile-sampling.txt", "profile-update.txt", "bench.json"):
        if (out / name).exists():
            shutil.copy(out / name, run_dir / name)
    log = [json.loads(l) for l in (out / "rl_log.jsonl").read_text().splitlines()] if (out / "rl_log.jsonl").exists() else []
    big = [{"path": str(p), "size": p.stat().st_size} for p in (out / "ckpt.pt", out / "final.pt") if p.exists()]
    if big:
        run.record["big_files"] = big
    results = dict(rl_exit_status=code, out=str(out), start=start, **read_log(log), peak_gpu_mib=peak,
                   busy_percent_by_gpu={i: round(b[0], 1) for i, b in busy.items()},
                   busy_percent_last_10_min={i: round(b[2], 1) for i, b in busy.items()}, gpus=names,
                   wall_minutes=round((time.time() - began) / 60, 2))
    run.finish(results)
    print(json.dumps(results), flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()

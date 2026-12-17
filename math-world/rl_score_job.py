"""The scoring job labbook runs for learn-ai experiment 4 (python -m rl_score_job): one call of rl/score.py.

Settings (KEY=value on labbook request; a list is written with +, never a comma):
  MODELS    name=path pairs, the starting model first, e.g. start=<30M final.pt>+rl=<OUT>/final.pt (required)
  SETS      test sets: interpolate, extrapolate, or jsonl paths; default both and data/new_tests/all.jsonl. Any can be
            narrowed as name@group:count:samples (score.py)
  PER_KIND  questions per kind (0 or unset: all of them, which for DeepMind's two sets at 64 samples is 45 million answers
            a model, so give a number)
  OUT       where score.py writes; default /sc/arion/scratch/$USER/learn-ai/runs/<this job's folder name>
  KINDS SAMPLES TEMPERATURE BATCH CACHE_GB SEED   score.py's flags

scores.json goes in the job's folder; the per-question counts go to scratch, listed in run.json.
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time

from labbook import Run

from job import sample_gpus
from score_job import sha256

HERE = pathlib.Path(__file__).resolve().parent
KEYS = "PER_KIND KINDS SAMPLES TEMPERATURE BATCH CACHE_GB SEED".split()


def main():
    settings = {k: os.environ[k] for k in KEYS + ["MODELS", "SETS"] if os.environ.get(k)}
    if "MODELS" not in settings:
        sys.exit("rl_score_job: MODELS is required (name=path, joined with +)")
    models = settings["MODELS"].split("+")
    sets = settings.get("SETS", "interpolate+extrapolate+data/new_tests/all.jsonl").split("+")
    run = Run("exp-bceb77", settings=settings)
    run_dir = pathlib.Path(run.dir)
    out = pathlib.Path(os.environ.get("OUT") or pathlib.Path("/sc/arion/scratch") / os.environ.get("USER", "patila06") / "learn-ai/runs" / run_dir.name)
    args = [sys.executable, str(HERE / "rl" / "score.py"), "--models", *models, "--sets", *sets, "--out", str(out)]
    for key in KEYS:
        if key in settings:
            args += ["--" + key.lower().replace("_", "-"), settings[key].replace("+", ",")]
    print("rl_score_job:", " ".join(args), flush=True)
    hashes = {}
    hasher = threading.Thread(target=lambda: hashes.update({m: sha256(m.split("=", 1)[1]) for m in models}))
    hasher.start()
    peak, names, busy, stop = {}, {}, {}, threading.Event()
    sampler = threading.Thread(target=sample_gpus, args=(peak, names, stop, busy, run_dir / "gpu-busy-live.json"), daemon=True)
    sampler.start()
    began = time.time()
    code = subprocess.call(args, cwd=HERE)
    stop.set()
    sampler.join(timeout=30)
    hasher.join()
    results = dict(score_exit_status=code, models=hashes, sets=sets, out=str(out), peak_gpu_mib=peak,
                   busy_percent_by_gpu={i: round(b[0], 1) for i, b in busy.items()},
                   busy_percent_last_10_min={i: round(b[2], 1) for i, b in busy.items()}, gpus=names,
                   wall_minutes=round((time.time() - began) / 60, 2))
    if (out / "scores.json").exists():
        for p in [out / "scores.json", *out.glob("examples-*.json")]:
            shutil.copy(p, run_dir / p.name)
        s = json.loads((out / "scores.json").read_text())["sets"]
        results["all_kinds"] = {n: {m: v["table"]["all_kinds"] for m, v in r["models"].items()} for n, r in s.items()}
        results["against_first"] = {n: {m: v["all"] for m, v in r["against_first"].items()} for n, r in s.items()}
        run.record["big_files"] = [{"path": str(p), "size": p.stat().st_size} for p in sorted(out.glob("counts-*.jsonl"))]
    run.finish(results)
    print(json.dumps(results), flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()

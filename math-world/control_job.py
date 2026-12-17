"""The control's jobs, run by labbook for learn-ai experiment 4 (python -m control_job): ordinary training on the RL problems.

STAGE (required):
  data   CPU only: rl/control_data.py makes the RL run's problems again. Settings: RUN (the RL job's folder), DATA (where to)
  trial  rl/control.py with several peak rates, judged on fresh problems. Settings: START DATA LRS ALSO
  full   rl/control.py with the chosen rate, then rl/score.py on its weights, as the RL run was scored. Settings: START DATA
         LRS (one) MODELS (earlier models: name=counts file) SETS SAMPLES CACHE_GB. The scorer reads the questions while the
         training still has the GPU, and starts when it has ended (the GPU takes one program at a time).
Lists are written with +, never a comma. OUT: default /sc/arion/scratch/$USER/learn-ai/runs/<this job's folder name>.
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
KEYS = "STAGE RUN DATA START LRS ALSO MODELS SETS SAMPLES CACHE_GB WINDOWS PROCESSES STEPS OUT".split()


def main():
    s = {k: os.environ[k] for k in KEYS if os.environ.get(k)}
    need = {"data": ["RUN", "DATA"], "trial": ["START", "DATA", "LRS"], "full": ["START", "DATA", "LRS", "MODELS", "SETS"]}
    if s.get("STAGE") not in need or any(k not in s for k in need[s["STAGE"]]):
        sys.exit(f"control_job: STAGE and its settings are required: {need}")
    run = Run("exp-bceb77", settings=s)
    run_dir = pathlib.Path(run.dir)
    out = pathlib.Path(s.get("OUT") or pathlib.Path("/sc/arion/scratch") / os.environ.get("USER", "patila06") / "learn-ai/runs" / run_dir.name)
    out.mkdir(parents=True, exist_ok=True)
    py, began, peak, names, busy, stop = sys.executable, time.time(), {}, {}, {}, threading.Event()

    def call(*args):
        print("control_job:", " ".join(map(str, args)), flush=True)
        return [py, *map(str, args)]

    if s["STAGE"] == "data":
        args = call(HERE / "rl" / "control_data.py", s["RUN"], s["DATA"], "--processes", s.get("PROCESSES", "16"))
        code = subprocess.call(args + (["--steps", s["STEPS"]] if "STEPS" in s else []), cwd=HERE)
        report = pathlib.Path(s["DATA"]) / "report.json"
        run.finish(dict(exit_status=code, wall_minutes=round((time.time() - began) / 60, 2), **(json.loads(report.read_text()) if report.exists() else {})))
        sys.exit(code)

    sampler = threading.Thread(target=sample_gpus, args=(peak, names, stop, busy, run_dir / "gpu-busy-live.json"), daemon=True)
    sampler.start()
    train = [HERE / "rl" / "control.py", "--start", s["START"], "--data", s["DATA"], "--out", out, "--lr", s["LRS"].replace("+", ",")]
    train += ["--also", s["ALSO"].replace("+", ",")] if "ALSO" in s else []
    train += ["--windows", s["WINDOWS"]] if "WINDOWS" in s else []
    scorer, free = None, out / "gpu-is-free"
    if s["STAGE"] == "full":
        free.unlink(missing_ok=True)
        args = [HERE / "rl" / "score.py", "--models", *s["MODELS"].split("+"), f"control={out / 'final.pt'}", "--sets", *s["SETS"].split("+"),
                "--out", out, "--samples", s.get("SAMPLES", "64"), "--cache-gb", s.get("CACHE_GB", "30"), "--wait", free]
        scorer = subprocess.Popen(call(*args), cwd=HERE)
    code = subprocess.call(call(*train), cwd=HERE)
    trained = round((time.time() - began) / 60, 2)
    if scorer is not None:
        if code == 0:
            free.touch()
            code = scorer.wait()
        else:
            scorer.kill()
    stop.set()
    sampler.join(timeout=30)
    for p in [out / n for n in ("control.json", "train_log.jsonl", "scores.json")] + list(out.glob("examples-*.json")):
        if p.exists():
            shutil.copy(p, run_dir / p.name)
    results = dict(exit_status=code, out=str(out), minutes_training=trained, wall_minutes=round((time.time() - began) / 60, 2), peak_gpu_mib=peak,
                   busy_percent_by_gpu={i: round(b[0], 1) for i, b in busy.items()},
                   busy_percent_last_10_min={i: round(b[2], 1) for i, b in busy.items()}, gpus=names, start_sha256=sha256(s["START"]))
    if (out / "control.json").exists():
        c = json.loads((out / "control.json").read_text())
        results.update(check=c["check"], runs=c["runs"], best=c.get("best"))
    if (out / "scores.json").exists():
        sets = json.loads((out / "scores.json").read_text())["sets"]
        results["all_kinds"] = {n: {m: v["table"]["all_kinds"] for m, v in r["models"].items()} for n, r in sets.items()}
        results["against"] = {n: {p: v["all"] for p, v in r["against"].items()} for n, r in sets.items()}
    run.record["big_files"] = [{"path": str(p), "size": p.stat().st_size, "sha256": sha256(p)} for p in sorted(out.glob("final*.pt")) + sorted(out.glob("counts-*.jsonl"))]
    run.finish(results)
    print(json.dumps(results), flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()

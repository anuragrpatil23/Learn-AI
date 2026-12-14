"""The job labbook runs for learn-ai experiment 3 (python -m job): one call of train.py.

labbook starts `python -m <module>` with no arguments and hands the request's settings over as
environment variables, so this reads them, starts train.py with the matching flags, samples GPU
memory while it runs, and writes the run's record (run.json) with labbook.

Settings (KEY=value on labbook request; all optional except SIZE):
  SIZE GPUS MICRO MAX_STEPS SYNTHETIC DATA MINUTES CKPT_MINUTES WARM BATCH LR SEED COMPILE BUDGET
      passed to train.py as --size, --gpus, ... (see train.py)
  OUT        where train.py writes checkpoints and its log; default
             /sc/arion/scratch/$USER/learn-ai/runs/<this job's folder name>. A chain of jobs that
             resumes one model gives every job the same OUT.
  DROP_CKPT  1: delete ckpt.pt at the end (speed trials, whose weights mean nothing)

results in run.json: pieces_per_s after warm-up (mean of the 100-step windows after step 100,
all GPUs together), the steps it covers, peak GPU memory per GPU (nvidia-smi, MiB, the whole
process's use, cache included), the GPU names, and train.py's exit status.
"""
import collections
import json
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time

from labbook import Run

HERE = pathlib.Path(__file__).resolve().parent
FLAGS = {
    "SIZE": "--size", "GPUS": "--gpus", "MICRO": "--micro", "MAX_STEPS": "--max-steps",
    "SYNTHETIC": "--synthetic", "DATA": "--data", "MINUTES": "--minutes",
    "CKPT_MINUTES": "--ckpt-minutes", "WARM": "--warm", "KEEP_HOURS": "--keep-hours", "STALL_SECONDS": "--stall-seconds", "FINAL_CKPT": "--final-ckpt", "ATTENTION": "--attention",
    "COMPILE_MODE": "--compile-mode", "BATCH": "--batch", "LR": "--lr", "SEED": "--seed",
    "COMPILE": "--compile", "BUDGET": "--budget",
    "SNAPSHOTS": "--snapshots", "N_SNAPSHOTS": "--n-snapshots", "RAM": "--ram", "WEIGHT_SNAPSHOTS": "--weight-snapshots",
}  # fmt: skip
WARM_STEP = 100


def sample_gpus(peak, names, stop, busy=None, path=None):
    """Every 2 s, keep each visible GPU's highest memory use (MiB) in peak, by its index. With `busy`, also each
    GPU's average busy share, as [mean percent, samples, mean over the last 10 minutes], written to `path` every
    minute so a long job can be checked while it runs."""
    recent, wrote = {}, 0.0
    while not stop.is_set():
        try:
            rows = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=20, check=False,
            ).stdout.splitlines()
        except (OSError, subprocess.TimeoutExpired):
            rows = []
        for row in rows:
            parts = [p.strip() for p in row.split(",")]
            if len(parts) == 5 and parts[2].isdigit():
                i = parts[0]
                names[i] = f"{parts[1]} ({parts[3]} MiB)"
                peak[i] = max(peak.get(i, 0), int(parts[2]))
                if busy is not None and parts[4].isdigit():
                    mean, n, _ = busy.get(i, (0.0, 0, 0.0))
                    last = recent.setdefault(i, collections.deque(maxlen=300))
                    last.append(int(parts[4]))
                    busy[i] = [mean + (last[-1] - mean) / (n + 1), n + 1, sum(last) / len(last)]
        if path is not None and time.time() - wrote > 60:
            path.write_text(json.dumps({"busy_percent_samples_last10min": busy, "peak_mib": peak}))
            wrote = time.time()
        stop.wait(2)


def main():
    settings = {k: os.environ[k] for k in list(FLAGS) + ["OUT", "DROP_CKPT"] if os.environ.get(k)}
    if "SIZE" not in settings:
        sys.exit("job: SIZE is required (1m, 10m, 30m, 300m, 3b)")
    run = Run("exp-936cac", settings=settings)
    run_dir = pathlib.Path(run.dir)
    scratch = pathlib.Path("/sc/arion/scratch") / os.environ.get("USER", "patila06") / "learn-ai"
    out = pathlib.Path(settings.get("OUT") or scratch / "runs" / run_dir.name)
    args = [sys.executable, str(HERE / "train.py"), "--out", str(out)]
    if "DATA" not in settings:
        args += ["--data", "unused-synthetic" if settings.get("SYNTHETIC") == "1" else ""]
    for key, flag in FLAGS.items():
        if key in settings:
            args += [flag, settings[key]]
    if settings.get("SNAPSHOTS") == "1":
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE,
                                capture_output=True, text=True, check=False).stdout.strip()
        args += ["--run-id", run_dir.name, "--commit", commit]
    print("job:", " ".join(args), flush=True)

    peak, names, stop = {}, {}, threading.Event()
    busy = {}
    sampler = threading.Thread(target=sample_gpus, args=(peak, names, stop, busy, run_dir / "gpu-busy-live.json"), daemon=True)
    sampler.start()
    started = time.time()
    code = subprocess.call(args, cwd=HERE)
    stop.set()
    sampler.join(timeout=30)

    log = []
    log_path = out / "train_log.jsonl"
    if log_path.exists():
        log = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    warm = [r for r in log if r["step"] > WARM_STEP and r["step"] % 100 == 0]
    for name in ("train_log.jsonl", "config.json", "state.json", "examples.json"):
        if (out / name).exists():
            shutil.copy(out / name, run_dir / name)
    if settings.get("DROP_CKPT") == "1":
        for name in ("ckpt.pt", "ckpt.pt.tmp"):
            (out / name).unlink(missing_ok=True)
    big = [
        {"path": str(p), "size": p.stat().st_size}
        for p in (out / "ckpt.pt", out / "final.pt") if p.exists()
    ]
    if big:
        run.record["big_files"] = big  # sha256 is added when a file is kept for good
    results = {
        "train_exit_status": code,
        "out": str(out),
        "steps": log[-1]["step"] if log else 0,
        "pieces_per_s_after_warmup": (sum(r["pieces_per_s"] for r in warm) / len(warm)) if warm else None,
        "warmup_windows": [r["step"] for r in warm],
        "pieces_per_s_by_window": {r["step"]: r["pieces_per_s"] for r in log},
        "peak_gpu_mib": peak,
        "busy_percent_by_gpu": {i: round(b[0], 1) for i, b in busy.items()},
        "gpus": names,
        "wall_minutes": round((time.time() - started) / 60, 2),
        "last_loss": log[-1]["loss"] if log else None,
    }
    run.finish(results)
    print(json.dumps({k: v for k, v in results.items() if k != "pieces_per_s_by_window"}), flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()

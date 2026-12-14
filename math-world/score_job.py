"""The scoring job labbook runs for learn-ai experiment 3 (python -m score_job): one call of evaluate.py.

labbook starts `python -m <module>` with no arguments and hands the request's settings over as
environment variables. This reads them, runs evaluate.py on a trained model's final weights,
writes scores.json into the job's folder, and records the per-area numbers in run.json.

Settings (KEY=value on labbook request):
  CKPT      the weights to score, e.g. <training out>/final.pt (required)
  DATA      the prepared test sets (default: dat-ba8885's prepared/ in scratch)
  PER_KIND  questions per kind; 0 or unset scores the full test sets (trials use a small number)

results in run.json: the checkpoint's path, size and sha256; per test set, the per-area and
all_kinds accuracy, answer loss and question loss; questions scored, safety stops and
one_pass_disagree; peak GPU memory; evaluate.py's exit status.
"""
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import threading
import time

from labbook import Run

from job import sample_gpus

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_DATA = pathlib.Path("/sc/arion/scratch") / os.environ.get("USER", "patila06") / "datasets/dat-ba8885/prepared"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    settings = {k: os.environ[k] for k in ("CKPT", "DATA", "PER_KIND") if os.environ.get(k)}
    if "CKPT" not in settings:
        sys.exit("score_job: CKPT is required (the final.pt to score)")
    ckpt = pathlib.Path(settings["CKPT"])
    data = settings.get("DATA") or str(DEFAULT_DATA)
    run = Run("exp-936cac", settings=settings)
    run_dir = pathlib.Path(run.dir)
    out = run_dir / "scores.json"
    args = [sys.executable, str(HERE / "evaluate.py"), "--ckpt", str(ckpt), "--data", data,
            "--out", str(out)]
    if settings.get("PER_KIND", "0") != "0":
        args += ["--per-kind", settings["PER_KIND"]]
    print("score_job:", " ".join(args), flush=True)
    ckpt_record = {"path": str(ckpt), "size": ckpt.stat().st_size}
    hasher = threading.Thread(target=lambda: ckpt_record.update(sha256=sha256(ckpt)))
    hasher.start()  # beside the scoring, so the GPU doesn't wait for it

    peak, names, stop = {}, {}, threading.Event()
    busy = {}
    sampler = threading.Thread(target=sample_gpus, args=(peak, names, stop, busy, run_dir / "gpu-busy-live.json"), daemon=True)
    sampler.start()
    started = time.time()
    code = subprocess.call(args, cwd=HERE)
    stop.set()
    sampler.join(timeout=30)
    hasher.join()

    results = {"evaluate_exit_status": code, "ckpt": ckpt_record, "data": data,
               "per_kind": int(settings.get("PER_KIND", "0")), "scores": str(out)}
    if out.exists():
        scores = json.loads(out.read_text())
        for name in ("interpolate", "extrapolate"):
            s = scores.get(name) or {}
            results[name] = {k: s.get(k) for k in ("questions", "safety_stops", "one_pass_disagree",
                                                   "seconds", "per_area")}
    results["peak_gpu_mib"] = peak
    results["busy_percent_by_gpu"] = {i: round(b[0], 1) for i, b in busy.items()}
    results["gpus"] = names
    results["wall_minutes"] = round((time.time() - started) / 60, 2)
    run.finish(results)
    print(json.dumps(results), flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()

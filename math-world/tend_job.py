"""The job labbook runs for learn-ai experiment 8 (python -m tend_job): one call of tend/live.py.

Settings (KEY=value on labbook request): RUN (the run's folder on scratch; a job given an earlier job's RUN goes on
from its ckpt.pt; never two at once) and DATA are required; KEYS is
guard.py's file, for the tender's scripts, which run beside training on spare cores (tend/side.py). The rest are live.py's flags in capitals.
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

HERE = pathlib.Path(__file__).resolve().parent
KEYS = "RUN DATA PIECES SIZE BATCH WARM SEED RAM EVERY RULE CKPT_MINUTES MINUTES START BENCH".split()


def main():
    settings = {k: os.environ[k] for k in KEYS if os.environ.get(k)}
    if "RUN" not in settings or "DATA" not in settings:
        sys.exit("tend_job: RUN and DATA are required")
    run = Run("exp-002a74", settings=settings)
    run_dir, out = pathlib.Path(run.dir), pathlib.Path(settings["RUN"])
    args = [sys.executable, str(HERE / "tend" / "live.py")]
    for k, v in settings.items():
        args += ["--" + k.lower().replace("_", "-"), v]
    print("tend_job:", " ".join(args), flush=True)
    peak, names, busy, stop = {}, {}, {}, threading.Event()
    sampler = threading.Thread(target=sample_gpus, args=(peak, names, stop, busy, run_dir / "gpu-busy-live.json"), daemon=True)
    sampler.start()
    side = subprocess.Popen([sys.executable, str(HERE / "tend" / "side.py"), settings["RUN"], settings["DATA"]], cwd=HERE)
    samples = open(run_dir / "gpu-samples.csv", "w")  # twice a second, with the time, so any stretch can be read by itself
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used", "--format=csv,noheader,nounits", "-lms", "500"], stdout=samples)
    started = time.time()
    code = subprocess.call(args, cwd=HERE)
    stop.set()
    side.terminate()  # stops the script it is running, too
    side.wait()
    smi.terminate()
    smi.wait()
    samples.close()
    sampler.join(timeout=30)
    for name in ("run.json", "state.json", "log.md", "applied.jsonl", "train_log.jsonl", "bench-profile.txt"):
        if (out / name).exists():
            shutil.copy(out / name, run_dir / ("live-" + name))
    state = json.loads((out / "state.json").read_text()) if code == 0 else {}
    big = [p for p in (out / "ckpt.pt", out / "final.pt") if p.exists()]
    if big:
        run.record["big_files"] = [{"path": str(p), "size": p.stat().st_size} for p in big]
    results = dict(exit_status=code, run=str(out), busy_percent_by_gpu={i: round(b[0], 1) for i, b in busy.items()},
                   busy_last_10_min={i: round(b[2], 1) for i, b in busy.items()}, peak_gpu_mib=peak, gpus=names,
                   wall_minutes=round((time.time() - started) / 60, 2), **{k: state.get(k) for k in ("step", "pieces", "share", "done", "pool_questions", "seconds")})
    run.finish(results)
    print(json.dumps(results), flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()

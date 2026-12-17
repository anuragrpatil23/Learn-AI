"""Runs the tender's scripts on the training job's spare CPU cores (learn-ai experiment 8). tend_job.py starts it.

The tender writes <run>/scripts/<name>.py (under another name first, then renamed). Scripts run one at a time, oldest
first, from math-world/ with tend/ importable and RUN, DATA, KEYS in the environment. What a script prints goes to
<name>.out; when it ends, <name>.done holds its exit code and seconds. A script never sees the GPU, has 3 cores, 16 GB
and 20 minutes, and runs as a process of its own: if it crashes, hangs or grows too big, it alone is stopped.
"""
import json, os, pathlib, resource, signal, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
CORES, GB, MINUTES = 3, 16, 20


def limits():
    os.setsid()
    os.nice(10)
    if hasattr(os, "sched_setaffinity"):  # Linux: no more than these cores, whatever the script starts
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-CORES:])
        resource.setrlimit(resource.RLIMIT_DATA, (GB << 30, GB << 30))


def run_one(f, env, minutes=MINUTES):
    t = time.time()
    with open(f.with_suffix(".out"), "w") as out:
        p = subprocess.Popen([sys.executable, "-u", str(f)], cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT, preexec_fn=limits)
        try:
            code = p.wait(minutes * 60)
        except subprocess.TimeoutExpired:
            code = f"stopped after {minutes} minutes"
        except BaseException:
            os.killpg(p.pid, signal.SIGKILL)
            raise
        try:
            os.killpg(p.pid, signal.SIGKILL)  # and anything it left running
        except (ProcessLookupError, PermissionError):
            pass
    f.with_suffix(".done").write_text(json.dumps(dict(exit=code, seconds=round(time.time() - t, 1), started=t)))


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    run, data = pathlib.Path(sys.argv[1]), sys.argv[2]
    d = run / "scripts"
    d.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, RUN=str(run), DATA=data, KEYS=os.environ.get("KEYS", ""), CUDA_VISIBLE_DEVICES="", ZONE_WORKERS=str(CORES),
               PYTHONPATH=os.pathsep.join([str(ROOT / "tend"), str(ROOT)]), **{k: str(CORES) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
    while True:
        waiting = sorted((f for f in d.glob("*.py") if not f.with_suffix(".done").exists()), key=lambda f: f.stat().st_mtime)
        if waiting:
            run_one(waiting[0], env)
        time.sleep(2)


if __name__ == "__main__":
    main()

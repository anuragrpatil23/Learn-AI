"""The RL problem zone (learn-ai experiment 4). Plain standard library, so any Python 3.8+ can import it.

    from zone import generate, levels, LEVELS, TRAIN_KINDS, HELD_OUT_KINDS
    generate("comparison__sort", 3, 1000, seed=0)  ->  [{question, answer, kind, level}, ...]

The same arguments always give the same problems, whatever the number of worker processes.
A question whose exact text is in DeepMind's interpolate or extrapolate files for these kinds, or in our new
test set, is never returned (blocked.bin). The problems come from DeepMind's generator in its own pinned
environment, rl_env/.venv; make it once with setup.sh.
"""
import atexit, json, os, pathlib, subprocess, threading

HERE = pathlib.Path(__file__).resolve().parent
PYTHON = HERE / ".venv" / "bin" / "python"
CHUNK = 250  # problems per request; part of the recipe, so changing it changes the problems

_A = "{} ops ({} numbers), size {}: {}"
_ARITH = {1: _A.format(3, 4, "3 to 5.3", "within train-easy"), 2: _A.format(4, 5, "3 to 5.3", "top of train-easy"),
          3: _A.format(4, 5, "5.3 to 7.7", "within train-medium"), 4: _A.format(5, 6, "5.3 to 7.7", "top of train-medium"),
          5: _A.format(5, 6, "7.7 to 10", "within train-hard"), 6: _A.format(6, 7, "7.7 to 10", "top of train-hard"),
          7: _A.format(7, 8, "8 to 10", "longer than any training text"),
          8: _A.format(8, 9, "8 to 10", "longer than any training text, one op short of extrapolation")}
_S = "{} numbers, size {}: {}"
_SORT = {1: _S.format(3, "3 to 5.3", "within train-easy"), 2: _S.format(4, "3 to 5.3", "within train-easy"),
         3: _S.format(5, "5.3 to 7.7", "within train-medium"), 4: _S.format(6, "7.7 to 10", "within train-hard"),
         5: _S.format(7, "8 to 10", "top of train-hard"),
         6: _S.format(8, "8 to 10", "more numbers than any training text, one short of extrapolation"),
         7: _S.format(8, "10 to 11.9", "as level 6, with size just under extrapolation's 12")}
_P = "{} letters picked, bag of up to {}: {}"
_PROB = {1: _P.format(2, 10, "easier than the training text"), 2: _P.format(2, 20, "training text"),
         3: _P.format(3, 20, "training text"), 4: _P.format(4, 12, "training text, smaller bags"),
         5: _P.format(4, 20, "top of the training text, one letter short of extrapolation")}

_LEVELS = {"arithmetic__add_sub_multiple": _ARITH, "arithmetic__mul_div_multiple": _ARITH, "comparison__sort": _SORT,
           "probability__swr_p_level_set": _PROB, "probability__swr_p_sequence": _PROB}
TRAIN_KINDS = list(_LEVELS)
LEVELS = {k: max(v) for k, v in _LEVELS.items()}

_HELD = {"comparison__kth_biggest": ["_composed", "_more"], "comparison__closest": ["_composed", "_more"],
         "arithmetic__mixed": ["_longer"], "numbers__round_number": ["_composed", "_big"],
         "algebra__polynomial_roots": ["_composed", "_big"]}
HELD_OUT_KINDS = [k + s for k, ends in _HELD.items() for s in [""] + ends]  # RL must never see these


def levels(kind):
    """{level: what it means} for one kind, easiest first."""
    return dict(_LEVELS[kind])


class _Pool:
    def __init__(self, size):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "DYLD_", "VIRTUAL_ENV"))}
        env.update(PYTHONHASHSEED="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        if not PYTHON.exists():
            raise RuntimeError(f"{PYTHON} is missing: run {HERE / 'setup.sh'} once")
        self.pid, self.lock = os.getpid(), threading.Lock()
        self.procs = [subprocess.Popen([str(PYTHON), "-W", "ignore", str(HERE / "worker.py")], env=env, text=True,
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE) for _ in range(size)]

    def run(self, requests):
        """Each process takes the next request as soon as it is free; replies come back in request order."""
        replies, waiting, turn = [None] * len(requests), iter(enumerate(requests)), threading.Lock()

        def serve(p):
            while True:
                with turn:
                    i, r = next(waiting, (None, None))
                if r is None:
                    return
                try:
                    p.stdin.write(json.dumps(r) + "\n")
                    p.stdin.flush()
                    line = p.stdout.readline()
                    replies[i] = json.loads(line) if line else dict(error="generator process died")
                except Exception as e:
                    replies[i] = dict(error=f"{type(e).__name__}: {e}")
                    return

        with self.lock:
            threads = [threading.Thread(target=serve, args=(p,)) for p in self.procs]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        bad = next((r["error"] if r else "not run" for r in replies if not r or "error" in r), None)
        if bad:
            self.close()
            raise RuntimeError("generator: " + bad)
        return replies

    def close(self):
        if self.pid == os.getpid():
            for p in self.procs:
                p.kill()
                p.wait()


_pool, _making = None, threading.Lock()


def _get_pool():
    global _pool
    with _making:
        if _pool is None or _pool.pid != os.getpid() or any(p.poll() is not None for p in _pool.procs):
            _pool = _Pool(int(os.environ.get("ZONE_WORKERS", min(4, os.cpu_count() or 1))))
            atexit.register(_pool.close)
        return _pool


def generate(kind, level, n, seed, _block=True, _stats=None):
    if kind not in _LEVELS:
        raise ValueError(f"{kind} is not an RL kind; RL may use {TRAIN_KINDS}")
    if level not in _LEVELS[kind]:
        raise ValueError(f"{kind} has levels 1 to {LEVELS[kind]}, not {level}")
    asks = [dict(kind=kind, level=int(level), seed=int(seed), chunk=c, n=min(CHUNK, n - c * CHUNK), block=_block)
            for c in range((n + CHUNK - 1) // CHUNK)]
    replies = _get_pool().run(asks)
    if _stats is not None:
        _stats["dropped"] = _stats.get("dropped", 0) + sum(r["dropped"] for r in replies)
    return [dict(question=q, answer=a, kind=kind, level=int(level)) for r in replies for q, a in r["made"]]

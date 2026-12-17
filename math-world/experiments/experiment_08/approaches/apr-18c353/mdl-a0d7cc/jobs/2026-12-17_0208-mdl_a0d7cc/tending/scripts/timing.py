"""Trial: seconds for the tender's usual checks on this job's spare cores, and whether the limits hold."""
import os, pathlib, resource, time
import numpy as np, torch
R = pathlib.Path(os.environ["RUN"])
g = resource.getrlimit(resource.RLIMIT_DATA)
print("cores", sorted(os.sched_getaffinity(0)), "torch threads", torch.get_num_threads(), "data limit GB", g[0] / 2**30, "sees a GPU:", torch.cuda.is_available(), "nice", os.nice(0), flush=True)
for gb in (8, 17):  # np.empty only reserves, so nothing is filled even if the limit fails
    try:
        x = np.empty(gb << 30, np.uint8); print(f"reserving {gb} GB: allowed"); del x
    except MemoryError:
        print(f"reserving {gb} GB: refused")
from look import at, snaps
from fresh import random_sums, spellings, check
step = int(snaps(R)[-1].name)
t = time.time(); L = at(R, step); print(f"look.at({step}): {time.time() - t:.2f} s", flush=True)
sums = [q for q, _ in random_sums(64, numbers=(2, 4), seed=5)]
qs = [f"What is {s}?" for s in sums]
t = time.time(); L.run(qs[:32]); print(f"L.run, 32 questions, everything kept: {time.time() - t:.2f} s", flush=True)
cases = spellings(random_sums(18, numbers=(2, 3), seed=6))
t = time.time(); check(R, step, cases, os.environ["KEYS"], show=0); print(f"fresh.check, {len(cases)} cases: {time.time() - t:.2f} s", flush=True)
t, n = time.time(), 0
for l in range(L.c.n_layer):
    for h in range(L.c.n_head):
        def zero(site, layer, x):
            if site == "z" and layer == l:
                x = x.clone(); x[:, :, h] = 0
                return x
        L.run(qs, edit=zero, keep=()); n += 1
print(f"L.run, 64 questions, one head zeroed, {n} heads: {time.time() - t:.2f} s", flush=True)
c = resource.getrusage(resource.RUSAGE_SELF)
print(f"peak memory {c.ru_maxrss / 2**20:.2f} GB, processor seconds {c.ru_utime + c.ru_stime:.0f}")

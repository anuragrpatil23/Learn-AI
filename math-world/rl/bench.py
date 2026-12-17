"""Where one step's time goes on this GPU, and which way of decoding is quickest (learn-ai experiment 4).

Takes grpo.py's flags. Makes one batch of problems at the levels the 30M model trains at, then runs each way three times,
reading the GPU's busy share every 0.1 s, so each part has a share of its own:
  sampling  with new problems each turn, as in training: batches kept to a few sizes (as now), any size (as in the trials),
            and any size without cuDNN's attention; then the same problems again
  update    as it is now
Then one sampling and one update are timed operation by operation (profile-sampling.txt, profile-update.txt).
Writes bench.json. Nothing is trained that is kept.
"""
import json, pathlib, subprocess, sys, threading, time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import grpo  # noqa: E402  (also puts math-world on the path)
import problems as Pr  # noqa: E402
import sample as Sa  # noqa: E402
from evaluate import load  # noqa: E402


class Busy:
    """The GPU's busy share from nvidia-smi, with the time each reading arrived."""
    def __init__(self):
        self.rows = []
        try:
            self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-lms", "100",
                                       "-i", f"GPU-{torch.cuda.get_device_properties(0).uuid}" if torch.cuda.is_available() else "0"],
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            threading.Thread(target=self.read, daemon=True).start()
        except OSError:
            self.p = None

    def read(self):
        for line in self.p.stdout:
            if line.strip().isdigit():
                self.rows.append((time.time(), int(line)))

    def between(self, a, b):
        got = [v for t, v in self.rows if a + 0.2 <= t <= b]  # a reading covers the moments before it
        return round(float(np.mean(got)), 1) if got else None


def main():
    a = grpo.parser().parse_args()
    dev, out = grpo.device(), pathlib.Path(a.out)
    amp = dev == "cuda"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(2, grpo.cores()))
    source = Pr.StandIn() if a.source == "standin" else Pr.Generator(a.source)
    kinds = list(source.m.TRAIN_KINDS) if a.kinds == "all" else a.kinds.split(",")
    levels = Pr.Levels(kinds, source.top, hold=True)
    levels.level = {k: 7 if k == "arithmetic__add_sub_multiple" else source.top(k) for k in kinds}
    feed = Pr.Feed(source, levels, kinds, a.problems, a.seed, shares={x.split(":")[0]: float(x.split(":")[1]) for x in a.shares.split(",") if x})
    batches = [feed._make(i, levels.level) for i in range(7)]
    probs = batches[0]
    net, _ = load(a.ckpt, dev)
    ref, _ = load(a.ckpt, dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0)  # the model stays as it is, so every turn does the same work
    gen = torch.Generator(device=dev)
    busy, result = Busy(), {}

    turn = [0]

    def fresh():
        """The next batch, which no earlier turn of this way has met. The last turns say what training would see."""
        turn[0] += 1
        return draw(batches[turn[0] % len(batches)], turn[0])

    def draw(probs=batches[0], seed=0):
        gen.manual_seed(a.seed + seed)
        return Sa.sample(net, [p["prompt"] for p in probs], [p["gold"] for p in probs], a.k, a.temperature, dev,
                         new=a.max_answer, batch=a.sample_batch, cache_gb=a.cache_gb, bf16=amp, gen=gen)

    def timed(name, run, turns=3):
        t = [time.time()]
        for _ in range(turns):
            last = run()
            if amp:
                torch.cuda.synchronize()
            t.append(time.time())
        result[name] = dict(seconds=[round(y - x, 3) for x, y in zip(t, t[1:])], busy_percent=busy.between(t[0], t[-1]),
                            **({"work": last["work"]} if isinstance(last, dict) and "work" in last else {}))
        print(name, json.dumps(result[name]), flush=True)
        (out / "bench.json").write_text(json.dumps(result, indent=1))
        return last

    draw()  # takes the memory and starts the GPU up
    for name, grid, cudnn in (("sampling, few sizes", True, True), ("sampling, any size", False, True),
                              ("sampling, any size, no cuDNN", False, False), ("sampling, few sizes, no cuDNN", True, False)):
        Sa.GRID, turn[0] = grid, 0
        if amp:
            torch.backends.cuda.enable_cudnn_sdp(cudnn)
        timed(name, fresh, turns=6)
    Sa.GRID = True
    if amp:
        torch.backends.cuda.enable_cudnn_sdp(True)
    s = timed("sampling, few sizes, the same problems again", draw)
    adv, use = grpo.advantages(s["right"])
    rows, where = grpo.rows_of(probs, s, use)
    train = lambda: grpo.update(net, ref, opt, rows, adv[where[:, 0], where[:, 1]], a, dev, amp, np.random.default_rng(0))
    timed("update", train)
    result["attempts_trained_on"] = len(rows)
    acts = [torch.profiler.ProfilerActivity.CPU] + ([torch.profiler.ProfilerActivity.CUDA] if amp else [])
    for name, run in (("sampling", fresh), ("update", train)):
        prof = torch.profiler.profile(activities=acts)
        prof.__enter__()
        t = time.time()
        run()
        grpo.write_profile(prof, out / f"profile-{name}.txt", time.time() - t)
    result["memory"] = grpo.gpu_memory()
    (out / "bench.json").write_text(json.dumps(result, indent=1))
    print("done", flush=True)
    if busy.p:
        busy.p.kill()


if __name__ == "__main__":
    main()

"""The batch-size test for one model size (learn-ai experiment 3; python -m batch_test, through labbook).

Batch size is free; only the pieces read are fixed. This compares settings by the loss reached after the same
number of pieces, in short runs that each go through the whole learning-rate schedule:

1. Noise scale: how many windows a step needs before the batch's slope is mostly signal (McCandlish et al. 2018:
   the spread of single-piece slopes over the squared length of the true slope). Measured on saved weights of
   an already trained model, from early to late in its training, because it grows as training goes on and the
   short runs only see the start.
2. The short runs, one after another, each scored on the same held-out interpolation questions.

Settings (KEY=value on labbook request):
  SIZE      the size to test
  CONFIGS   batch:lr+batch:lr+...  in windows per step and peak learning rate ("+", as bsub splits on commas)
  BUDGET    questions each short run reads
  WARM MICRO DATA   as in job.py
  ALSO      out folders of finished short runs with the same BUDGET, to score beside these ("+" between)
  NOISE     a trained run's folder with picture_raw/<step>.weights.npz (optional)
  PER_KIND  held-out questions per kind (default 500)
"""
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import evaluate as Ev
import model as Mo
from train import Split, pack, prefetch

HERE = pathlib.Path(__file__).resolve().parent


def noise_scale(net, split, dev, groups=192, windows=32, seed=99):
    """(noise scale in pieces, pieces per window). Each group's slope is the mean over its scored pieces."""
    order = np.random.default_rng(seed).permutation(split.n)[:groups * windows * 40]

    def gen():
        pos = 0
        for _ in range(groups):
            b, pos = pack(split, order, pos, windows)
            yield b
    ps = list(net.parameters())
    total, sq, n = [torch.zeros_like(p) for p in ps], 0.0, 0
    for b in prefetch(gen()):
        y = torch.from_numpy(b["y"]).to(dev)
        mask = Mo.doc_mask(torch.from_numpy(b["doc"]).to(dev), dev.startswith("cuda"))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            s = net(torch.from_numpy(b["x"]).to(dev), mask)
        g = torch.autograd.grad(F.cross_entropy(s.float().view(-1, s.shape[-1]), y.view(-1), ignore_index=-1), ps)
        sq = sq + sum((x.float() ** 2).sum() for x in g)
        for t, x in zip(total, g):
            t += x
        n += int((b["y"] >= 0).sum())
    mean_sq = float(sum(((t / groups) ** 2).sum() for t in total))
    spread = (float(sq) / groups - mean_sq) * groups / (groups - 1)  # of one group's slope
    signal = mean_sq - spread / groups
    per_group = n / groups
    return (spread * per_group / signal if signal > 0 else float("inf")), per_group / windows


def main():
    from labbook import Run
    s = {k: os.environ[k] for k in ("SIZE", "CONFIGS", "BUDGET", "WARM", "MICRO", "DATA", "ALSO", "NOISE", "PER_KIND")
         if os.environ.get(k)}
    run = Run("exp-936cac", settings=s)
    run_dir = pathlib.Path(run.dir)
    scratch = pathlib.Path("/sc/arion/scratch") / os.environ.get("USER", "patila06") / "learn-ai/runs" / run_dir.name
    dev, started = "cuda", time.time()
    res = {"noise_scale": [], "short_runs": []}

    test = Split(pathlib.Path(s["DATA"]) / "interpolate", ram=True)
    if s.get("NOISE"):
        net, st = Ev.load(pathlib.Path(s["NOISE"]) / "final.pt", dev)
        files = sorted((pathlib.Path(s["NOISE"]) / "picture_raw").glob("*.weights.npz"), key=lambda p: int(p.name.split(".")[0]))
        steps = np.array([int(f.name.split(".")[0]) for f in files])
        for share in (0.005, 0.02, 0.1, 0.3, 0.6, 1.0):
            f = files[int(np.abs(steps - share * st["step"]).argmin())]
            w = np.load(f)
            net.load_state_dict({n: torch.from_numpy(w[n]).to(dev) for n in net.state_dict()})
            b, per_window = noise_scale(net, test, dev)
            res["noise_scale"].append(dict(step=int(f.name.split(".")[0]), share_of_training=share, pieces=b, windows=b / per_window))
            print(json.dumps(res["noise_scale"][-1]), flush=True)
        del net

    rng = np.random.default_rng(5)
    idx = np.concatenate([rng.choice(np.where(test.kind == k)[0], int(s.get("PER_KIND", 500)), replace=False)
                          for k in range(len(test.kinds))])
    outs = [pathlib.Path(p) for p in s.get("ALSO", "").split("+") if p]
    code = 0
    for c in [None] * len(outs) + s["CONFIGS"].split("+"):
        if c is None:
            out = outs.pop(0)
        else:
            batch, lr = c.split(":")
            out = scratch / f"batch{batch}-lr{lr}"
            torch.cuda.empty_cache()
            code = subprocess.call([sys.executable, str(HERE / "train.py"), "--size", s["SIZE"], "--data", s["DATA"],
                                    "--out", str(out), "--batch", batch, "--lr", lr, "--budget", s["BUDGET"],
                                    "--warm", s.get("WARM", "0.1"), "--micro", s.get("MICRO", "0")], cwd=HERE)
            if code:
                break
        net, st = Ev.load(out / "final.pt", dev)
        L = Ev.losses(net, test, idx, dev)
        conf = json.loads((out / "config.json").read_text())
        res["short_runs"].append(dict(out=str(out), batch=conf["batch"], lr=conf["lr"], steps=st["step"], pieces=st["pieces"],
                                      loss=float((L[:, 0] + L[:, 2]).sum() / (L[:, 1] + L[:, 3]).sum()),
                                      question_loss=float(L[:, 0].sum() / L[:, 1].sum()),
                                      answer_loss=float(L[:, 2].sum() / L[:, 3].sum()), accuracy=float(L[:, 4].mean())))
        print(json.dumps(res["short_runs"][-1]), flush=True)
        del net
        (run_dir / "batch_test.json").write_text(json.dumps(res, indent=1))
    res["exit_status"], res["wall_minutes"] = code, round((time.time() - started) / 60, 2)
    run.finish(res)
    sys.exit(code)


if __name__ == "__main__":
    main()

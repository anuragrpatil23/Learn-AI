"""Which way of running the same arithmetic is fastest for one size (python -m speed_test, through labbook).

Every variant trains on the same windows with the same walls between questions: attention by flex_attention or by
PyTorch's fused attention with a full mask, and torch.compile with or without its longer search. The first loss of
each is recorded, to show they compute the same thing. Then one pass of the first variant is profiled by GPU kernel.

Settings: SIZE, MICRO, DATA, SECONDS_EACH (default 100)
"""
import gc
import json
import os
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F

import model as Mo
from train import Split, pack

VARIANTS = [("flex", "default"), ("dense", "default"), ("flex", "max-autotune"), ("dense", "max-autotune")]


def main():
    from labbook import Run
    s = {k: os.environ[k] for k in ("SIZE", "MICRO", "DATA", "SECONDS_EACH") if os.environ.get(k)}
    run = Run("exp-936cac", settings=s)
    dev, micro, secs = "cuda", int(s.get("MICRO", 64)), float(s.get("SECONDS_EACH", 100))
    torch.backends.cuda.matmul.allow_tf32 = True
    sp = Split(pathlib.Path(s["DATA"]) / "interpolate", ram=True)
    order = np.random.default_rng(1).permutation(sp.n)
    bs, pos = [], 0
    for _ in range(16):
        b, pos = pack(sp, order, pos, micro)
        bs.append(b)
    res = []

    def one(net, fwd, b, att):
        x, y = torch.from_numpy(b["x"]).to(dev), torch.from_numpy(b["y"]).to(dev)
        mask = Mo.doc_mask(torch.from_numpy(b["doc"]).to(dev), att == "flex")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = fwd(x, mask)
        l = F.cross_entropy(out.float().view(-1, out.shape[-1]), y.view(-1), ignore_index=-1)
        l.backward()
        return l.detach()

    top = None
    for att, mode in VARIANTS:
        torch.manual_seed(1234)
        net = Mo.GPT(Mo.Config(vocab=354, **Mo.SIZES[s["SIZE"]])).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-5, fused=True)
        fwd = torch.compile(net, mode=mode)
        r = dict(attention=att, compile=mode)
        try:
            t = time.time()
            r["first_loss"] = float(one(net, fwd, bs[0], att))
            for b in bs[1:8]:
                one(net, fwd, b, att)
            torch.cuda.synchronize()
            r["ready_s"] = round(time.time() - t, 1)
            torch.cuda.reset_peak_memory_stats()
            t, n, i = time.time(), 0, 0
            while time.time() - t < secs:
                for _ in range(8):  # 8 passes to a step, as in training with 512 windows
                    b = bs[i % 16]; i += 1
                    l = one(net, fwd, b, att)
                    n += int((b["doc"] < 1000).sum())
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
                l.item()
            r["pieces_per_s"] = round(n / (time.time() - t))
            r["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
            if top is None:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
                    one(net, fwd, bs[0], att)
                    torch.cuda.synchronize()
                top = [dict(name=e.key[:160], ms=round(e.self_device_time_total / 1000, 2), calls=e.count)
                       for e in sorted(p.key_averages(), key=lambda e: -e.self_device_time_total)[:20]]
        except Exception as e:  # one variant failing shouldn't lose the others
            r["error"] = repr(e)[:500]
        res.append(r)
        print(json.dumps(r), flush=True)
        del net, opt, fwd
        gc.collect(); torch.cuda.empty_cache()
    print(json.dumps(top), flush=True)
    run.finish({"variants": res, "kernels": top})


if __name__ == "__main__":
    main()

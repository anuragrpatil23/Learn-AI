"""Ordinary training on the RL run's problems: next-piece prediction, no reward (learn-ai experiment 4, the control).

As experiment 3 trained: every piece of a question and its answer is predicted, packed windows of 512 with walls between
questions, AdamW, slopes cut at length 1, and train.py's schedule (a short rise, then down to a tenth of the peak). It reads
each of the run's problems once, in the run's order. --lr may list several peak rates: each starts again from the same
weights, and is judged by first tries on check.jsonl (fresh problems at the top levels, no test set).

  python rl/control.py --start <30M final.pt> --data <control_data's folder> --out <dir> --lr 1e-4[,3e-4,...] [--also rl=<final.pt>]

Writes final-<rate>.pt for each rate (final.pt when there is one rate), control.json and train_log.jsonl.
"""
import argparse, json, math, os, pathlib, sys, time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import grpo  # noqa: E402  (also puts math-world on the path)
import problems as Pr  # noqa: E402
import sample as Sa  # noqa: E402
import model as Mo  # noqa: E402
from evaluate import load  # noqa: E402
from train import Split, lr_at, pack, prefetch  # noqa: E402


def first_tries(net, probs, dev):
    s = Sa.sample(net, [p["prompt"] for p in probs], [p["gold"] for p in probs], 1, 0, dev, cache_gb=20)
    kinds = sorted({p["kind"] for p in probs})
    out = {k: round(float(np.mean([s["right"][j, 0] for j, p in enumerate(probs) if p["kind"] == k])), 4) for k in kinds}
    return dict(out, mean=round(float(np.mean(list(out.values()))), 4))


def batches(split, windows):
    order, pos = np.arange(split.n), 0
    while pos < split.n:
        b, pos = pack(split, order, pos, windows)
        yield b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", required=True, help="peak learning rate, or several with commas")
    ap.add_argument("--also", default="", help="name=path of other models to judge on check.jsonl, with commas")
    ap.add_argument("--windows", type=int, default=128, help="per step, as experiment 3's 30M run")
    ap.add_argument("--warm", type=float, default=0.01)
    ap.add_argument("--compile", type=int, default=1)
    a = ap.parse_args()
    dev, out, data = grpo.device(), pathlib.Path(a.out), pathlib.Path(a.data)
    cuda = dev == "cuda"
    out.mkdir(parents=True, exist_ok=True)
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
    split = Split(data / "train", ram=True)
    cut = Pr.Cutter()
    check = [cut.problem(json.loads(line)) for line in (data / "check.jsonl").read_text().splitlines()]
    net, _ = load(a.start, dev)
    config = net.c.__dict__
    start = {k: v.clone() for k, v in net.state_dict().items()}
    result = dict(settings=vars(a), questions=int(split.n), pieces=int(split.offsets[-1]), check={}, runs={})

    def judge(name):
        result["check"][name] = first_tries(net.eval(), check, dev)
        print(name, result["check"][name], flush=True)
        (out / "control.json").write_text(json.dumps(result, indent=1))

    judge("start")
    for x in [x for x in a.also.split(",") if x]:
        name, path = x.split("=", 1)
        net.load_state_dict(torch.load(path, map_location=dev, weights_only=False)["model"])
        judge(name)
    fwd = torch.compile(net) if (a.compile and cuda) else net
    rates = [float(x) for x in a.lr.split(",")]
    log = open(out / "train_log.jsonl", "w")
    for rate in rates:
        net.load_state_dict(start)
        net.train()
        decay = [p for n, p in net.named_parameters() if p.dim() == 2 and "embed" not in n]
        other = [p for n, p in net.named_parameters() if not (p.dim() == 2 and "embed" not in n)]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}],
                                lr=rate, betas=(0.9, 0.95), eps=1e-8, fused=cuda)
        t, done, step = time.time(), 0, 0
        for b in prefetch(batches(split, a.windows)):
            for g in opt.param_groups:
                g["lr"] = lr_at(done / split.n, rate, a.warm)
            x, y, doc = (torch.from_numpy(b[k]).to(dev) for k in ("x", "y", "doc"))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                s = fwd(x, Mo.doc_mask(doc, cuda))
            each = F.cross_entropy(s.float().view(-1, s.shape[-1]), y.view(-1), ignore_index=-1, reduction="none")
            loss = each.sum() / (y >= 0).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            slope = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            done += b["questions"]
            step += 1
            if step % 50 == 0 or done >= split.n:
                answers = torch.from_numpy(b["part"]).to(dev).view(-1) == 2
                row = dict(rate=rate, step=step, questions=done, lr=opt.param_groups[0]["lr"], loss=round(float(loss.detach()), 4),
                           answer_loss=round(float(each.detach()[answers].mean()), 4), slope=round(float(slope), 3), seconds=round(time.time() - t, 1))
                if not (math.isfinite(row["loss"]) and math.isfinite(row["slope"])):
                    raise RuntimeError(f"a loss or slope is not a number: {row}")
                log.write(json.dumps(row) + "\n")
                log.flush()
                if step % 250 == 0 or done >= split.n:
                    print(row, flush=True)
        assert done == split.n, (done, split.n)  # every problem read, once
        result["runs"][f"{rate:g}"] = dict(steps=step, questions=done, seconds=round(time.time() - t, 1))
        judge(f"{rate:g}")
        path = out / ("final.pt" if len(rates) == 1 else f"final-{rate:g}.pt")
        grpo.save(path, net, config, dict(control_steps=step, questions=done, lr=rate, start=a.start))
        del opt
    if len(rates) > 1:  # the rule, fixed before any was seen: the best mean share right on the fresh problems
        result["best"] = max((f"{r:g}" for r in rates), key=lambda r: result["check"][r]["mean"])
        (out / "control.json").write_text(json.dumps(result, indent=1))
        print("best rate:", result["best"], flush=True)


if __name__ == "__main__":
    main()

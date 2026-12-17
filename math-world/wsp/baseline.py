"""Ten-shot fine-tuning, the baseline (learn-ai experiment 7).

  wsp/baseline.py full|attn0 SEED      # then wsp/verify.py on data/wsp/baseline/<which>-s<SEED>.pt

AdamW on the 10 tight train sums (answer pieces and <end> only), 5 at a time, order set by the seed. `attn0` trains
only blocks.0.attn (qkv and out). Each seed looks at the validation score 32 times, as many as the agent has:
4 learning rates, 8 checkpoints each. The best look is kept; a tie goes to the earlier one (smaller rate, fewer steps).
"""
import json, sys, time

import torch
import torch.nn.functional as F

import core as C

RATES = (1e-5, 3e-5, 1e-4, 3e-4)
LOOKS = (5, 10, 20, 40, 80, 160, 320, 640)


def main():
    which, seed = sys.argv[1], int(sys.argv[2])
    dev, train = C.device(), C.read("train.json")["tight"]
    val = C.read("private/validation.json")["tight"]
    start, data = C.start_state(), C.Texts(train)
    n = max(map(len, data.rows))
    x, y = torch.zeros(10, n, dtype=torch.long), torch.full((10, n), -1)
    for i, r in enumerate(data.rows):  # predict from <sep> on
        r, s = torch.from_numpy(r), int(data.sep[i])
        x[i, :len(r)] = r
        y[i, s:len(r) - 1] = r[s + 1:]
    x, y = x.to(dev), y.to(dev)
    best, looks, t0 = None, [], time.time()
    for lr in RATES:
        net = C.make_net(start, dev)
        net.requires_grad_(which == "full")
        if which == "attn0":
            net.blocks[0].attn.requires_grad_(True)
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr)
        g, step = torch.Generator().manual_seed(seed), 0
        while step < LOOKS[-1]:
            for b in torch.randperm(10, generator=g).split(5):
                loss = F.cross_entropy(net(x[b]).flatten(0, 1), y[b].flatten(), ignore_index=-1)
                opt.zero_grad(); loss.backward(); opt.step()
                step += 1
                if step in LOOKS:
                    v = C.accuracy(net, val, dev)
                    looks.append(dict(lr=lr, step=step, loss=float(loss), train=C.accuracy(net, train, dev), validation=v))
                    print(which, seed, looks[-1], flush=True)
                    if best is None or v > best[0]:
                        best = (v, {k: p.detach().cpu().clone() for k, p in net.state_dict().items()}, looks[-1])
    d = C.STORE / "baseline"
    d.mkdir(parents=True, exist_ok=True)
    keep = {k: p for k, p in best[1].items() if not torch.equal(p, start[k])}
    torch.save(keep, d / f"{which}-s{seed}.pt")
    (C.PRIVATE / "results").mkdir(exist_ok=True)
    (C.PRIVATE / "results" / f"{which}-s{seed}.looks.json").write_text(json.dumps(dict(best=best[2], looks=looks), indent=1))
    print("best", which, seed, best[2], f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

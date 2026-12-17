"""Sparse autoencoders on the 30M maths model, for learn-ai experiment 5 (superposition).

A layer's numbers at one piece of text are written as a sum of a few directions out of a long list
("features"); the list is learnt. If the model gave each feature a neuron of its own, each learnt
direction on the MLP would point along one neuron.

  train    collect activations at a layer (the 2,048 MLP neurons after GELU, and the 512-wide residual
           stream after the block) and train top-k autoencoders at several dictionary sizes
  Weights go to data/interp/sae/ (not in git), numbers to interp/out/sae/.

  .venv-train/bin/python interp/sae.py --layers 1 5 8
"""
import argparse, json, pathlib, sys, time

import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import model as Mo
from evaluate import load
from train import Split, pack

OUT, WEIGHTS = HERE / "out" / "sae", ROOT / "data" / "interp" / "sae"
CKPT = ROOT / "data" / "runs" / "maths-30m" / "final.pt"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
K = 32
SEED = 5


def rows(w):
    """Which places in a batch of windows are used: real pieces, except the first piece of each question. That piece
    sees nothing before it, and its residual stream is about 6 times longer than the others', so it would swamp the fit."""
    return (w["doc"] < 1000) & (np.diff(w["doc"], axis=1, prepend=0) == 0)


def questions(split, n_pieces, skip=0):
    """Windows of whole random training questions holding about n_pieces pieces, all kinds mixed."""
    order = np.random.default_rng(SEED).permutation(split.n)[skip:skip + n_pieces // 20 + 20000]
    pos, got, ws = 0, 0, []
    while got < n_pieces:
        b, new = pack(split, order, pos, 32)
        b["qi"] = order[pos:new]
        got += int(rows(b).sum()); pos = new
        ws.append(b)
    return ws, skip + pos


@torch.no_grad()
def collect(net, ws, layer):
    """MLP neurons and residual stream at `layer`, one row per real piece, in reading order (float16)."""
    keep, hs = {}, []
    b = net.blocks[layer]
    hs.append(b.up.register_forward_hook(lambda m, i, o: keep.__setitem__("mlp", F.gelu(o))))
    hs.append(b.register_forward_hook(lambda m, i, o: keep.__setitem__("resid", o)))
    n = sum(int(rows(w).sum()) for w in ws)
    out = {"mlp": torch.empty(n, 4 * net.c.d, dtype=torch.float16, device=DEV),
           "resid": torch.empty(n, net.c.d, dtype=torch.float16, device=DEV)}
    p = 0
    for w in ws:
        doc = torch.from_numpy(w["doc"]).to(DEV)
        net(torch.from_numpy(w["x"]).to(DEV), Mo.doc_mask(doc, False))
        real = torch.from_numpy(rows(w)).to(DEV).view(-1).nonzero()[:, 0]
        for s in out:
            out[s][p:p + len(real)] = keep[s].flatten(0, 1)[real].half()
        p += len(real)
    for h in hs:
        h.remove()
    return out


class SAE(torch.nn.Module):
    """x ~ mean + scale * (sum of the top K features x their unit directions + b)."""

    def __init__(self, d, m, mean, scale, k=K):
        super().__init__()
        W = F.normalize(torch.randn(m, d, device=mean.device), dim=1)
        self.dec = torch.nn.Parameter(W.clone())
        self.enc = torch.nn.Parameter(W.clone())
        self.b_enc = torch.nn.Parameter(torch.zeros(m, device=mean.device))
        self.b = torch.nn.Parameter(torch.zeros(d, device=mean.device))
        self.register_buffer("mean", mean); self.register_buffer("scale", scale)
        self.k = k

    def norm(self, x):
        return (x.float() - self.mean) / self.scale

    def scores(self, z):
        return (z - self.b) @ self.enc.T + self.b_enc

    def top(self, z):
        v, i = self.scores(z).topk(self.k, dim=-1)
        return v.relu(), i

    def feats(self, x):  # dense feature activations, for raw activations x
        s = self.scores(self.norm(x))
        v, i = s.topk(self.k, dim=-1)
        return torch.zeros_like(s).scatter_(-1, i, v.relu())

    def forward(self, x):  # raw activations in, raw reconstruction out
        return (self.feats(x) @ self.dec + self.b) * self.scale + self.mean


def train_sae(X, m, steps, batch=4096, lr=8e-4, log=None):
    torch.manual_seed(SEED)
    n, d = X.shape
    sub = X[torch.randperm(n, device=X.device)[:200000]].float()
    mean = sub.mean(0)
    scale = (sub - mean).pow(2).sum(1).mean().sqrt()
    sae = SAE(d, m, mean, scale)
    opt = torch.optim.Adam(sae.parameters(), lr=lr, betas=(0.9, 0.999))
    last = torch.zeros(m, device=X.device)  # steps since each feature last fired
    for t in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (t + 1) / 100) * min(1, (steps - t) / (0.25 * steps))
        z = sae.norm(X[torch.randint(0, n, (batch,), device=X.device)])
        s = sae.scores(z)
        v, i = s.topk(sae.k, dim=-1)
        a = torch.zeros_like(s).scatter(-1, i, v.relu())
        err = z - (a @ sae.dec + sae.b)
        loss = err.pow(2).sum(1).mean()
        last += 1
        last[(a.detach() > 0).any(0)] = 0
        dead = last > 100
        if t > 100 and t % 2 == 0:  # unused features are trained to explain what is left over
            sd = s.masked_fill(~dead, -1e9)
            v2, i2 = sd.topk(256, dim=-1)
            a2 = torch.zeros_like(s).scatter(-1, i2, v2.relu())
            loss = loss + (err.detach() - a2 @ sae.dec).pow(2).sum(1).mean() / 16
        opt.zero_grad(); loss.backward()
        with torch.no_grad():  # keep directions at length 1
            sae.dec.grad -= (sae.dec.grad * sae.dec).sum(1, keepdim=True) * sae.dec
        torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            sae.dec.data = F.normalize(sae.dec.data, dim=1)
        if log is not None and (t % 500 == 0 or t == steps - 1):
            log.append((t, float(err.detach().pow(2).sum(1).mean()), int(dead.sum())))
    return sae


@torch.no_grad()
def check(sae, X):
    """Held-out: share of spread explained, features used per piece, how often each feature fires."""
    fires = torch.zeros(len(sae.dec), device=X.device); sse = 0.0; l0 = 0.0
    mean = torch.zeros(X.shape[1], device=X.device); sq = 0.0
    for c in X.split(16384):
        a = sae.feats(c); z = sae.norm(c)
        sse += float((z - (a @ sae.dec + sae.b)).pow(2).sum()); fires += (a > 0).sum(0); l0 += float((a > 0).sum())
        mean += z.sum(0); sq += float(z.pow(2).sum())
    n = len(X); var = sq - n * float((mean / n).pow(2).sum())
    live = fires >= max(5, n * 1e-5)
    return dict(explained=1 - sse / var, per_piece=l0 / n, live=int(live.sum()), dead=int((~live).sum())), fires.cpu()


def save(sae, name, extra):
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    torch.save({"state": {k: v.cpu() for k, v in sae.state_dict().items()}, "k": sae.k, **extra}, WEIGHTS / f"{name}.pt")


def load_sae(name, dev=DEV):
    s = torch.load(WEIGHTS / f"{name}.pt", map_location=dev, weights_only=False)
    m, d = s["state"]["dec"].shape
    sae = SAE(d, m, s["state"]["mean"], s["state"]["scale"], s["k"])
    sae.load_state_dict(s["state"])
    return sae.to(dev).eval()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--layers", type=int, nargs="+", default=[1, 5, 8])
    a.add_argument("--pieces", type=int, default=800_000)
    a.add_argument("--held", type=int, default=200_000)
    a.add_argument("--steps", type=int, default=1500)
    a.add_argument("--mlp", type=int, nargs="*", default=[2048, 4096, 8192])
    a.add_argument("--resid", type=int, nargs="*", default=[1024, 4096, 8192])
    a.add_argument("--control", default="", help="'shuffle' or 'rotate' the MLP activations first")
    a = a.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    net, _ = load(CKPT, DEV)
    split = Split(ROOT / "data" / "prepared" / "train")
    tr, skip = questions(split, a.pieces)
    te, _ = questions(split, a.held, skip)
    print("pieces", sum(int(rows(w).sum()) for w in tr), "questions", sum(w["questions"] for w in tr), flush=True)
    todo = lambda L, site, m: not (OUT / (f"train_L{L}_{site}_{m}" + (f"_{a.control}" if a.control else "") + ".json")).exists()
    for L in a.layers:
        a_mlp, a_resid = [m for m in a.mlp if todo(L, "mlp", m)], [m for m in a.resid if todo(L, "resid", m)]
        if not a_mlp + a_resid:
            continue
        t0 = time.time()
        X, H = collect(net, tr, L), collect(net, te, L)
        print(f"L{L} collected {time.time()-t0:.0f}s", flush=True)
        for site, sizes in (("mlp", a_mlp), ("resid", a_resid)):
            if a.control:
                if site == "resid":
                    continue
                g = torch.Generator(device="cpu").manual_seed(SEED)
                if a.control == "shuffle":  # each neuron keeps its own values, but at random pieces
                    for Y in (X[site], H[site]):
                        for j in range(Y.shape[1]):
                            Y[:, j] = Y[torch.randperm(len(Y), device=DEV), j]
                else:
                    Q = torch.linalg.qr(torch.randn(2048, 2048, generator=g))[0].to(DEV)
                    for Y in (X[site], H[site]):
                        for s in range(0, len(Y), 65536):
                            Y[s:s + 65536] = (Y[s:s + 65536].float() @ Q).half()
            for m in sizes:
                t1, log = time.time(), []
                sae = train_sae(X[site], m, a.steps, log=log)
                r, fires = check(sae, H[site])
                name = f"L{L}_{site}_{m}" + (f"_{a.control}" if a.control else "")
                r.update(layer=L, site=site, size=m, k=K, steps=a.steps, seconds=round(time.time() - t1), control=a.control, log=log)
                save(sae, name, {"fires": fires, "held": len(H[site])})
                (OUT / f"train_{name}.json").write_text(json.dumps(r))
                print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "log"}, flush=True)
                del sae
        del X, H
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()

"""The loss surface around a training run, and the path the run took across it.

    python landscape.py <run out dir>          writes <out>/picture/landscape.json

The weights move in a space with as many directions as there are weights, so the surface can only be
drawn on a flat slice. The slice used here is the one the run itself moved in most: take the weights
at every snapshot, measure how far each sits from the final weights, and find the two directions that
hold most of that movement (principal components of the path, as in Li et al. 2018, "Visualizing the
loss landscape of neural nets"). The loss is then measured on a grid of points in that slice, on the
picture's drawn batch, and each snapshot is placed on the slice by its two coordinates.

Two numbers say how faithful the slice is, and both go into the file: the share of the path's
movement the two directions hold, and, for each snapshot, the loss at its true weights next to the
loss at its shadow on the slice. Needs the run to have saved every weight at every snapshot
(train.py --weight-snapshots 1, the default under 50M parameters).
"""
import json
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml

import evaluate as Ev
import formats as Fm
import model as Mo

GRID = 31      # points along each side of the grid
MARGIN = 0.25  # how far the grid reaches past the path, as a share of the path's extent


def drawn_batch(run_yaml):
    """The picture's 8 fixed windows, rebuilt from run.yaml: pieces, next pieces, question ids, parts."""
    wins = yaml.safe_load(open(run_yaml))["drawn_batch"]["windows"]
    T = len(wins[0]["pieces"])
    x = np.array([w["pieces"] for w in wins], np.int64)
    q = np.array([w["question"] for w in wins], np.int64)
    part = np.array([[{"q": 1, "a": 2}.get(p, 0) for p in w["part"]] for w in wins], np.int8)
    y = np.full_like(x, -1)
    y[:, :-1] = np.where(part[:, :-1] > 0, x[:, 1:], -1)
    doc = np.where(q > 0, q, 1000 + np.arange(T)[None, :])
    return x, y, doc, part


def flat(sd, names):
    return np.concatenate([sd[n].reshape(-1).astype(np.float32) for n in names])


def unflat(v, names, shapes):
    out, i = {}, 0
    for n, s in zip(names, shapes):
        k = int(np.prod(s))
        out[n] = torch.from_numpy(v[i:i + k].reshape(s).copy())
        i += k
    return out


def main(run):
    run = pathlib.Path(run)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    net, _ = Ev.load(run / "final.pt", dev)
    names = [n for n, _ in net.state_dict().items()]
    shapes = [tuple(v.shape) for v in net.state_dict().values()]
    files = sorted((run / "picture_raw").glob("*.weights.npz"), key=lambda p: int(p.name.split(".")[0]))
    if len(files) < 3:
        sys.exit("landscape: needs every weight saved at 3 or more snapshots (train.py --weight-snapshots 1)")
    steps = [int(f.name.split(".")[0]) for f in files]
    final = flat({k: v.cpu().numpy() for k, v in net.state_dict().items()}, names)

    # the path, as distances from the final weights; its two main directions from the small Gram matrix
    D = np.stack([flat(dict(np.load(f)), names) - final for f in files])
    G = D @ D.T
    val, vec = np.linalg.eigh(G)
    order = np.argsort(val)[::-1]
    val, vec = val[order], vec[:, order]
    dirs = np.stack([D.T @ vec[:, i] / np.sqrt(val[i]) for i in range(2)])  # unit length in weight space
    held = float(val[:2].sum() / val.sum())
    coords = D @ dirs.T                                                        # each snapshot on the slice

    x, y, doc, part = drawn_batch(run / "picture" / "run.yaml")
    X = torch.from_numpy(x).to(dev); Y = torch.from_numpy(y).to(dev)
    mask = Mo.doc_mask(torch.from_numpy(doc).to(dev), False)
    P = torch.from_numpy(part).to(dev)

    @torch.no_grad()
    def loss_at(v):
        net.load_state_dict({k: t.to(dev) for k, t in unflat(v, names, shapes).items()})
        s = net(X, mask)
        l = F.cross_entropy(s.float().view(-1, s.shape[-1]), Y.view(-1), ignore_index=-1, reduction="none").view(Y.shape)
        return float(l[P > 0].mean()), float(l[P == 2].mean())

    lo, hi = coords.min(0), coords.max(0)
    pad = (hi - lo) * MARGIN
    a_axis = np.linspace(lo[0] - pad[0], hi[0] + pad[0], GRID)
    b_axis = np.linspace(lo[1] - pad[1], hi[1] + pad[1], GRID)
    surface, answer = np.zeros((GRID, GRID)), np.zeros((GRID, GRID))
    for i, a in enumerate(a_axis):
        for j, b in enumerate(b_axis):
            surface[i, j], answer[i, j] = loss_at(final + a * dirs[0] + b * dirs[1])
        print(f"row {i + 1}/{GRID}", flush=True)

    path = []
    for k, (f, st) in enumerate(zip(files, steps)):
        true_l, true_a = loss_at(final + D[k])
        plane_l, plane_a = loss_at(final + coords[k, 0] * dirs[0] + coords[k, 1] * dirs[1])
        dist = float(np.linalg.norm(D[k]))
        kept = float(np.linalg.norm(coords[k]) / dist) if dist > 0 else 1.0
        path.append(dict(step=st, a=round(float(coords[k, 0]), 5), b=round(float(coords[k, 1]), 5),
                         loss=round(true_l, 4), loss_on_slice=round(plane_l, 4),
                         answer_loss=round(true_a, 4), answer_loss_on_slice=round(plane_a, 4),
                         distance_from_final=round(dist, 4), share_of_distance_on_slice=round(kept, 4)))
    net.load_state_dict({k: t.to(dev) for k, t in unflat(final, names, shapes).items()})

    out = dict(
        note=("the loss on the drawn batch over a flat slice of weight space through the final weights; the slice is "
              "spanned by the two directions the run moved in most (principal components of the snapshots' distances "
              "from the final weights). a and b are distances along those two directions, in weight units. path places "
              "each snapshot on the slice; loss is at its true weights, loss_on_slice at its shadow on the slice"),
        share_of_path_held=round(held, 4), directions_share=[round(float(v / val.sum()), 4) for v in val[:2]],
        grid=GRID, a=[round(float(v), 5) for v in a_axis], b=[round(float(v), 5) for v in b_axis],
        loss=[[round(float(v), 4) for v in r] for r in surface],
        answer_loss=[[round(float(v), 4) for v in r] for r in answer],
        path=path)
    Fm.write_json("landscape", out, run / "picture" / "landscape.json")  # refuses NaN: a non-finite loss stops here
    print("landscape", dict(snapshots=len(steps), share_of_path_held=held,
                            min_loss=float(surface.min()), final_loss=path[-1]["loss"]))


if __name__ == "__main__":
    main(sys.argv[1])

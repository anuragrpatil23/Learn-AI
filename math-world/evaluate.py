"""Score a trained model on the test sets, as the paper scores (learn-ai experiment 3).

Accuracy: each test question is given alone (its pieces and <sep>), the answer is generated
greedily until <end>, and it counts only if every piece matches. A safety stop far above
any real answer (100 pieces; the longest answer in the data is about 30) keeps a looping
reply from running on; how many replies reached it is reported.
Loss: per piece, counted with e, on the same questions, the answer's pieces (and <end>)
and the question's pieces kept apart. Areas are the mean over their kinds, as the paper.

  python evaluate.py --ckpt runs/x/final.pt --data data/prepared --out runs/x/result.json [--per-kind N]
"""
import argparse, collections, json, pathlib, time

import numpy as np
import torch
import torch.nn.functional as F

import model as Mo
from train import AREAS, Split, WINDOW, pack

SAFETY_STOP = 100


def load(ckpt, dev):
    s = torch.load(ckpt, map_location=dev, weights_only=False)
    net = Mo.GPT(Mo.Config(**s["config"])).to(dev)
    net.load_state_dict(s["model"])
    return net.eval(), s.get("state", {})


# Scoring runs in float32. In bfloat16 the step-by-step decode and the one-pass reading round differently, and
# near-ties then flip: 1.4% of answers disagreed on the 1M model on an H100, and 0 of 7,100 in float32.
BF16 = False


@torch.no_grad()
def losses(net, split, idx, dev, batch=64):
    """Per question: (question loss sum, question pieces, answer loss sum, answer pieces, answer right).

    The last column is 1 when the most likely piece is the right one at every answer position, given the
    right pieces before it. That is the same as greedy decoding giving the whole answer exactly: greedy picks
    the most likely piece each time, so it follows the right answer for as long as each pick is right, and
    the first wrong pick makes the answer wrong. One pass instead of one pass per answer piece."""
    use_flex = dev.startswith("cuda")
    out = np.zeros((len(idx), 5))
    order = np.asarray(idx)
    pos = 0
    while pos < len(order):
        b, new = pack(split, np.concatenate([order, order[:batch * 20]]), pos, batch)
        new = min(new, len(order))
        x = torch.from_numpy(b["x"]).to(dev)
        y = torch.from_numpy(b["y"]).to(dev)
        mask = Mo.doc_mask(torch.from_numpy(b["doc"]).to(dev), use_flex)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=BF16 and dev.startswith("cuda")):
            s = net(x, mask)
        l = F.cross_entropy(s.float().view(-1, s.shape[-1]), y.view(-1), ignore_index=-1, reduction="none").view(y.shape).cpu().numpy()
        hit = (s.argmax(-1) == y).cpu().numpy()
        # walk the windows in the same order pack filled them
        k = pos
        for w in range(b["x"].shape[0]):
            doc, part = b["doc"][w], b["part"][w]
            real = doc[doc < 1000]
            for d in range(1, (real.max() if len(real) else 0) + 1):
                if k >= new:
                    break
                sel = doc == d
                lq, la = l[w][sel & (part == 1)], l[w][sel & (part == 2)]
                out[k] = (lq.sum(), len(lq), la.sum(), len(la), float(hit[w][sel & (part == 2)].all()))
                k += 1
        pos = new
    return out


@torch.no_grad()
def greedy(net, split, idx, dev, end, batch=4096):
    """Per question: (correct, reached safety stop, generated piece ids)."""
    res = [None] * len(idx)
    by_len = collections.defaultdict(list)
    for j, qi in enumerate(idx):
        by_len[int(split.sep[qi]) + 1].append(j)
    for P, js in by_len.items():
        for c0 in range(0, len(js), batch):
            chunk = js[c0:c0 + batch]
            qs = [split.question(int(idx[j])) for j in chunk]
            prompt = torch.tensor(np.stack([q[:P] for q in qs]).astype(np.int64), device=dev)
            cache = [dict() for _ in net.blocks]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=BF16 and dev.startswith("cuda")):
                s = net(prompt, cache=cache, start=0)
                nxt = s[:, -1].argmax(-1)
                gen = [nxt]
                done = nxt == end
                for t in range(1, SAFETY_STOP):
                    if bool(done.all()):
                        break
                    s = net(nxt[:, None], cache=cache, start=P + t - 1)
                    nxt = s[:, -1].argmax(-1)
                    gen.append(nxt)
                    done |= nxt == end
            g = torch.stack(gen, 1).cpu().numpy()
            for r, j in enumerate(chunk):
                row = g[r].tolist()
                stopped = end not in row
                if not stopped:
                    row = row[:row.index(end) + 1]
                gold = qs[r][P:].tolist()  # answer pieces and <end>
                res[j] = (row == gold, stopped, row)
    return res


def summarise(split, idx, acc, ls):
    per_kind = {}
    kinds = split.kind[idx]
    for k in np.unique(kinds):
        sel = kinds == k
        L = ls[sel]
        per_kind[split.kinds[k]] = dict(n=int(sel.sum()), accuracy=float(acc[sel].mean()),
                                        answer_loss=float(L[:, 2].sum() / L[:, 3].sum()),
                                        question_loss=float(L[:, 0].sum() / L[:, 1].sum()))
    per_area = {}
    for a in AREAS:
        ks = [v for k, v in per_kind.items() if k.startswith(a + "__")]
        if ks:
            per_area[a] = {m: float(np.mean([v[m] for v in ks])) for m in ("accuracy", "answer_loss", "question_loss")}
    per_area["all_kinds"] = {m: float(np.mean([v[m] for v in per_kind.values()])) for m in ("accuracy", "answer_loss", "question_loss")}
    return per_kind, per_area


def evaluate(net, data, dev, per_kind_limit=0, pieces=None, seed=0, examples=10):
    end = 1
    result = {}
    for name in ("interpolate", "extrapolate"):
        split = Split(pathlib.Path(data) / name)
        if per_kind_limit:
            r = np.random.default_rng(seed)
            idx = np.concatenate([r.choice(np.where(split.kind == k)[0], per_kind_limit, replace=False)
                                  for k in range(len(split.kinds))])
        else:
            idx = np.arange(split.n)
        t = time.time()
        g = greedy(net, split, idx, dev, end)
        ls = losses(net, split, idx, dev)
        acc = np.array([x[0] for x in g])
        per_kind, per_area = summarise(split, idx, acc, ls)
        ex = []
        if pieces is not None:
            for j in np.random.default_rng(seed).choice(len(idx), examples, replace=False):
                q = split.question(int(idx[j])); s = int(split.sep[idx[j]])
                ex.append(dict(kind=split.kinds[split.kind[idx[j]]], shown="".join(pieces[i] for i in q[:s + 1]),
                               gold="".join(pieces[i] for i in q[s + 1:]),
                               reply="".join(pieces[i] for i in g[j][2]), correct=bool(g[j][0])))
        result[name] = dict(questions=int(len(idx)), safety_stops=int(sum(x[1] for x in g)),
                            one_pass_disagree=int((acc.astype(float) != ls[:, 4]).sum()),  # cross-check with the curve's accuracy
                            disagreeing=[dict(question=int(idx[j]), kind=split.kinds[split.kind[idx[j]]], greedy=bool(acc[j]),
                                              one_pass=bool(ls[j, 4])) for j in np.where(acc.astype(float) != ls[:, 4])[0][:200]],
                            per_area=per_area, per_kind=per_kind, examples=ex, seconds=round(time.time() - t, 1))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-kind", type=int, default=0, help="questions per kind (0 = all)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    pieces = json.loads(pathlib.Path(__file__).with_name("menu.json").read_text())["pieces"]
    net, state = load(a.ckpt, dev)
    r = evaluate(net, a.data, dev, a.per_kind, pieces)
    r["trained"] = state
    pathlib.Path(a.out).write_text(json.dumps(r, indent=1))
    for name in ("interpolate", "extrapolate"):
        print(name, {k: round(v["accuracy"], 3) for k, v in r[name]["per_area"].items()}, "safety stops", r[name]["safety_stops"])


if __name__ == "__main__":
    main()

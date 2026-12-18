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
from train import AREAS, Split, WINDOW, pack, prefetch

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
    n = len(idx)
    order = np.concatenate([np.asarray(idx), np.asarray(idx)[:batch * 20]])

    def windows():  # packed in a thread, while the GPU works on the batch before
        pos = 0
        while pos < n:
            b, new = pack(split, order, pos, batch)
            # each piece's question, as a place in `order`: pack fills windows in order, numbering from 1 in each
            doc = b["doc"]
            real = doc < 1000
            count = np.where(real, doc, 0).max(1)
            first = pos + np.concatenate([[0], np.cumsum(count)[:-1]])
            b["q"] = np.where(real, first[:, None] + doc - 1, 0)
            yield b
            pos = new
    # float64 sums where the device has them (MPS has not)
    total = torch.zeros((len(order), 5), device=dev, dtype=torch.float32 if dev.startswith("mps") else torch.float64)
    for b in prefetch(windows()):
        x = torch.from_numpy(b["x"]).to(dev)
        y = torch.from_numpy(b["y"]).to(dev)
        mask = Mo.doc_mask(torch.from_numpy(b["doc"]).to(dev), use_flex)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=BF16 and dev.startswith("cuda")):
            s = net(x, mask)
        l = F.cross_entropy(s.float().view(-1, s.shape[-1]), y.view(-1), ignore_index=-1, reduction="none")
        hit = (s.argmax(-1) == y).view(-1)
        part = torch.from_numpy(b["part"]).to(dev).view(-1)
        qa, an = (part == 1).to(total.dtype), (part == 2).to(total.dtype)
        l = l.to(total.dtype)
        total.index_add_(0, torch.from_numpy(b["q"]).to(dev).view(-1),
                         torch.stack([l * qa, qa, l * an, an, hit * an], 1))
    out = total[:n].cpu().numpy().astype(np.float64)
    out[:, 4] = out[:, 4] == out[:, 3]  # right at every answer position
    return out


@torch.no_grad()
def greedy(net, split, idx, dev, end, batch=4096, cache_gb=36, check_every=8):
    """Per question: (correct, reached safety stop, generated piece ids).

    Questions with prompts of one length go together, as many at once as `batch` and `cache_gb` (the attention
    cache, sized for the prompt plus 40 pieces) allow. Rows that have said <end> are dropped once they are
    half of the batch. The GPU is asked how many rows are left only every `check_every` steps, so the CPU can
    queue the next steps while the GPU works; rows that have ended keep going until then, and anything after
    their first <end> is cut, so the replies are the same."""
    res = [None] * len(idx)
    by_len = collections.defaultdict(list)
    for j, qi in enumerate(idx):
        by_len[int(split.sep[qi]) + 1].append(j)
    c = net.c

    def chunks():  # prompts stacked in a thread, while the GPU works on the chunk before
        for P, js in by_len.items():
            m = max(1, min(batch, int(cache_gb * 1e9 / (c.n_layer * 2 * c.d * 4 * (P + 40)))))
            for c0 in range(0, len(js), m):
                chunk = js[c0:c0 + m]
                qs = [split.question(int(idx[j])) for j in chunk]
                yield P, chunk, qs, np.stack([q[:P] for q in qs]).astype(np.int64)

    for P, chunk, qs, prompt in prefetch(chunks()):
        cache = [dict() for _ in net.blocks]
        gen = torch.full((len(chunk), SAFETY_STOP), -1, dtype=torch.long, device=dev)
        rows = torch.arange(len(chunk), device=dev)  # which question each remaining row is
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=BF16 and dev.startswith("cuda")):
            nxt = net(torch.from_numpy(prompt).to(dev), cache=cache, start=0)[:, -1].argmax(-1)
            gen[rows, 0] = nxt
            done = nxt == end
            for t in range(1, SAFETY_STOP):
                if t % check_every:
                    nxt = net(nxt[:, None], cache=cache, start=P + t - 1)[:, -1].argmax(-1)
                    gen[rows, t] = nxt
                    done |= nxt == end
                    continue
                left = len(rows) - int(done.sum())
                if left == 0:
                    break
                if left <= len(rows) // 2:
                    keep = (~done).nonzero()[:, 0]
                    rows, nxt, done = rows[keep], nxt[keep], done[keep]
                    for k in cache:
                        k["k"], k["v"] = k["k"][keep], k["v"][keep]
                nxt = net(nxt[:, None], cache=cache, start=P + t - 1)[:, -1].argmax(-1)
                gen[rows, t] = nxt
                done |= nxt == end
        g = gen.cpu().numpy()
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
        split = Split(pathlib.Path(data) / name, ram=True)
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

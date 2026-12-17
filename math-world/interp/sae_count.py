"""One feature per neuron, or packed? Counts and labels for the autoencoders of sae.py (learn-ai experiment 5).

Writes, to interp/out/sae/:
  count_<name>.json     live features and neurons; how many neurons each feature is spread over; best single-neuron match
  known_L<layer>.json   known facts about a piece ("is a digit of the first number in a sum"): how well the best single
                        neuron, the best learnt feature and a straight-line reading of the whole layer each pick it out
  features_<name>.json  a label and top examples for every live feature (4,096-feature autoencoders)

  .venv-train/bin/python interp/sae_count.py --layers 5 1 8
"""
import argparse, json

import numpy as np
import torch

import sae as S
from evaluate import load
from train import Split

TEST = 200_000


def facts(split, ws):
    """Per used piece (the order collect() gives): its question, place, and what the text says about it."""
    pieces = json.loads((S.ROOT / "menu.json").read_text())["pieces"]
    digit = np.array([p.isdigit() for p in pieces]); word = np.array([len(p) > 1 and p.isalpha() for p in pieces])
    col = {k: [] for k in "qi pos cur prev prev2 next numord digpos left neg dec answer kind ansdig".split()}
    for w in ws:
        for q in w["qi"]:
            t = split.question(int(q)).astype(int); n = len(t); sep = int(split.sep[q])
            d = digit[t]
            starts = d & ~np.r_[False, d[:-1]]
            order = np.cumsum(starts) * d                      # which run of digits, from 1
            dp = np.zeros(n, int); lf = np.zeros(n, int)
            for i in range(n):
                dp[i] = (dp[i - 1] + 1 if i and d[i - 1] else 1) if d[i] else 0
            for i in range(n - 1, -1, -1):
                lf[i] = (lf[i + 1] + 1 if i + 1 < n and d[i + 1] else 1) if d[i] else 0
            prev = np.r_[-1, t[:-1]]; prev2 = np.r_[-1, -1, t[:-2]][:n]
            before = np.where(d, np.arange(n) - dp, -1)         # the piece just before the run of digits
            bp = np.where(before >= 0, t[before], -1)
            vals = dict(qi=np.full(n, q), pos=np.arange(n), cur=t, prev=prev, prev2=prev2, next=np.r_[t[1:], -1], numord=order,
                        digpos=dp, left=lf, neg=(bp == pieces.index("-")) * d, dec=(bp == pieces.index(".")) * d,
                        answer=np.arange(n) > sep, kind=np.full(n, split.kind[q]), ansdig=np.where(np.arange(n) > sep, dp, 0))
            for k, v in vals.items():
                col[k].append(v[1:])                           # the first piece is left out, as in collect()
    f = {k: np.concatenate(v).astype(np.int64) for k, v in col.items()}
    f["isdigit"], f["isword"] = digit[f["cur"]], word[f["cur"]]
    return f, pieces, digit, word


def known(f, pieces, digit, word, kinds):
    ix = {p: i for i, p in enumerate(pieces)}
    cur, prev, prev2 = f["cur"], f["prev"], f["prev2"]
    k = np.array(kinds)[f["kind"]]
    d, sp, q = f["isdigit"].astype(bool), cur == ix[" "], f["answer"] == 0
    val = np.array([int(p) if p.isdigit() else -1 for p in pieces])[cur]
    ops = np.isin(cur, [ix[o] for o in "+-*/"])
    prevdig = digit[prev] & (prev >= 0)
    add = k == "arithmetic__add_or_sub"
    minus = cur == ix["-"]
    area = lambda a: np.char.startswith(k.astype(str), a)
    return {
        "a digit": d, "the digit 7": val == 7, "an even digit": d & (val % 2 == 0), "a digit of 5 or more": val >= 5,
        "first digit of a number": f["digpos"] == 1, "second digit of a number": f["digpos"] == 2,
        "third digit of a number": f["digpos"] == 3, "fourth digit of a number": f["digpos"] == 4,
        "a digit of the question's first number": q & (f["numord"] == 1), "a digit of the question's second number": q & (f["numord"] == 2),
        "a digit of the first number in a sum": add & q & (f["numord"] == 1),
        "a digit right after a minus": d & (f["neg"] == 1), "a digit after a decimal point": d & (f["dec"] == 1),
        "a space": sp, "a space after a digit": sp & prevdig, "a space after + - * or /": sp & np.isin(prev, [ix[o] for o in "+-*/"]),
        "a space after a word": sp & word[prev] & (prev >= 0),
        "+ - * or /": ops, "plus": cur == ix["+"], "times": cur == ix["*"], "minus": minus,
        "minus between two terms": minus & (prev == ix[" "]) & ((digit[prev2] & (prev2 >= 0)) | (prev2 == ix[")"])),
        "a word": f["isword"].astype(bool), "a single letter": np.array([len(p) == 1 and p.isalpha() for p in pieces])[cur],
        "an answer piece": ~q, "an answer digit": ~q & d, "first digit of the answer": ~q & (f["ansdig"] == 1) & (f["prev"] == 2),
        "inside a sum question": add & q, "inside a calculus question": area("calculus") & q,
        "inside a probability question": area("probability") & q, "inside a comparison question": area("comparison") & q,
    }


def best_f1(A, y, cut):
    """A: N x U scores; y: bool N. The unit and threshold are chosen on the first `cut` rows, then scored on the rest."""
    best = (-1, 0, 0.0)
    ya = y[:cut].float()
    for s in range(0, A.shape[1], 1024):
        v, i = A[:cut, s:s + 1024].float().sort(dim=0, descending=True)
        tp = ya[i].cumsum(0)
        n = torch.arange(1, cut + 1, device=A.device).float()[:, None]
        f1 = 2 * tp / (n + ya.sum())
        f1[:-1][v[:-1] == v[1:]] = 0                           # a threshold cannot split equal values
        m, at = f1.max(0)
        u = int(m.argmax())
        if float(m[u]) > best[0]:
            best = (float(m[u]), s + u, float(v[at[u], u]))
    _, u, th = best
    p, yt = A[cut:, u].float() >= th, y[cut:]
    return float(2 * (p & yt).sum() / (p.sum() + yt.sum())), u


def probe(X, Y, cut):
    """Straight-line reading of the whole layer (ridge least squares), one column per fact."""
    Z = X.float(); mu = Z[:cut].mean(0); Z = Z - mu
    G = (Z[:cut].T @ Z[:cut]).cpu().double(); b = (Z[:cut].T @ (Y[:cut] - Y[:cut].mean(0))).cpu().double()
    W = torch.linalg.solve(G + 1e-4 * G.diagonal().mean() * torch.eye(len(G), dtype=torch.double), b)
    return Z @ W.float().to(X.device)


@torch.no_grad()
def acts(sae, X):
    return torch.cat([sae.feats(c).half() for c in X.split(16384)])


@torch.no_grad()
def corr(A, B):
    """Largest correlation of every column of A with any column of B, and which one."""
    n = len(A)
    ma = torch.stack([c.float().sum(0) for c in A.split(16384)]).sum(0) / n
    mb = torch.stack([c.float().sum(0) for c in B.split(16384)]).sum(0) / n
    xy = torch.zeros(A.shape[1], B.shape[1], device=A.device); sa = torch.zeros_like(ma); sb = torch.zeros_like(mb)
    for a, b in zip(A.split(16384), B.split(16384)):
        a, b = a.float() - ma, b.float() - mb
        xy += a.T @ b; sa += a.pow(2).sum(0); sb += b.pow(2).sum(0)
    return xy / (sa.sqrt()[:, None] * sb.sqrt()[None] + 1e-9)


def quant(x):
    return [round(float(v), 3) for v in np.percentile(x, [10, 25, 50, 75, 90])]


@torch.no_grad()
def count(name, sae, X, neurons):
    A = acts(sae, X)
    fires = (A > 0).sum(0); live = fires >= 5
    r = dict(name=name, features=len(live), live=int(live.sum()), neurons=neurons.shape[1],
             neurons_live=int(((neurons > 0.1).sum(0) >= 5).sum()), fires_share=quant((fires[live].float() / len(X)).cpu()))
    C = corr(A, neurons)[live]
    best, which = C.max(1)
    r["best_neuron_correlation"] = quant(best.cpu())
    r["features_matching_a_neuron"] = {str(t): int((best >= t).sum()) for t in (0.9, 0.8, 0.7, 0.5)}
    r["neurons_matched_by_a_feature"] = {str(t): int((C.max(0)[0] >= t).sum()) for t in (0.9, 0.8, 0.7, 0.5)}
    if sae.dec.shape[1] == neurons.shape[1]:
        d2 = sae.dec[live].pow(2)                              # share of the direction on each neuron (adds to 1)
        spread = (1 / d2.pow(2).sum(1)).cpu()                  # 1 = a single neuron; n = evenly over n neurons
        top = d2.max(1)[0].cpu()
        r["neurons_per_feature"] = quant(spread)
        r["share_on_top_neuron"] = quant(top)
        r["features_on_one_neuron"] = int((top >= 0.8).sum())  # 80% or more of the direction on one neuron
        r["features_over_10_neurons"] = int((spread > 10).sum())
        r["features_per_neuron"] = quant((d2 >= 0.05).sum(0).cpu())  # features with 5% or more of themselves on it
    D = sae.dec[live]; cs = D @ D.T; cs.fill_diagonal_(0)
    r["closest_other_feature_cos"] = quant(cs.abs().max(1)[0].cpu())
    return r, A, live, best, which


def label(A, live, f, pieces, kinds):
    """For every feature, the description (from a fixed list of kinds of fact) that best picks out its strong firings."""
    n, m = A.shape
    at, val = [], []
    peak = A.max(0)[0].float()
    strong = A.float() > 0.25 * peak if n * m < 3e9 else None
    r, c = (strong.nonzero().cpu().numpy().T if strong is not None else np.concatenate(
        [(lambda z, o: z.T + np.array([[o], [0]]))((A[o:o + 50000].float() > 0.25 * peak).nonzero().cpu().numpy(), o) for o in range(0, n, 50000)], 1))
    nf = np.bincount(c, minlength=m)
    P = [p if p != " " else "space" for p in pieces]
    name = lambda i: P[i] if i >= 0 else "start"
    V = len(pieces) + 1
    fam = {
        "piece": (f["cur"], lambda i: f"'{name(i)}'"),
        "pair": ((f["prev"] + 1) * V + f["cur"], lambda i: f"'{name(i % V)}' after '{name(i // V - 1)}'"),
        "before": (f["prev"] + 1, lambda i: f"the piece after '{name(i - 1)}'"),
        "next": (f["next"] + 1, lambda i: f"just before '{name(i - 1)}'"),
        "kind": (f["kind"], lambda i: f"anywhere in {kinds[i]}"),
        "kind+piece": (f["kind"] * V + f["cur"], lambda i: f"'{name(i % V)}' in {kinds[i // V]}"),
        "digit place": (np.where(f["isdigit"], f["digpos"], -1), lambda i: f"digit number {i} of a number"),
        "number": (np.where(f["isdigit"] & (f["answer"] == 0), f["numord"], -1), lambda i: f"a digit of number {i} in the question"),
        "number+place": (np.where(f["isdigit"] & (f["answer"] == 0), f["numord"] * 100 + np.minimum(f["digpos"], 99), -1), lambda i: f"digit {i % 100} of number {i // 100} in the question"),
        "digit+place": (np.where(f["isdigit"], f["cur"] * 100 + np.minimum(f["digpos"], 99), -1), lambda i: f"'{name(i // 100)}' as digit {i % 100} of a number"),
        "digit+number": (np.where(f["isdigit"] & (f["answer"] == 0), f["cur"] * 100 + np.minimum(f["numord"], 99), -1), lambda i: f"'{name(i // 100)}' in number {i % 100} of the question"),
        "answer place": (np.where(f["answer"] & f["isdigit"], f["digpos"], -1), lambda i: f"digit {i} of a number in the answer"),
        "answer piece": (np.where(f["answer"], f["cur"], -1), lambda i: f"'{name(i)}' in the answer"),
        "class": (np.where(f["isdigit"], 0, np.where(f["isword"], 1, np.where(f["cur"] == pieces.index(" "), 2, 3))), lambda i: ["any digit", "any word", "any space", "any other mark"][i]),
        "space kind": (np.where(f["cur"] == pieces.index(" "), np.where(np.isin(f["prev"], [i for i, p in enumerate(pieces) if p.isdigit()]), 0, 1), -1), lambda i: ["a space after a digit", "a space after anything but a digit"][i]),
        "question place": (f["pos"], lambda i: f"piece {i} of the question"),
    }
    best = [("", 0.0, "")] * m
    for fn, (ids, say) in fam.items():
        tot = np.bincount(ids[ids >= 0])
        key = ids[r]; ok = key >= 0
        u, cnt = np.unique(c[ok] * 10_000_000 + key[ok], return_counts=True)
        ff, kk = u // 10_000_000, u % 10_000_000
        f1 = 2 * cnt / (nf[ff] + tot[kk])
        o = np.argsort(f1)                                     # the last write per feature is its best
        for a, b, s in zip(ff[o], kk[o], f1[o]):
            if s > best[a][1]:
                best[a] = (say(int(b)), float(s), fn)
    return best, nf


def examples(A, live, f, split, pieces, per=5):
    v, i = A.float().topk(60, dim=0); v, i = v.cpu().numpy(), i.cpu().numpy()
    out = {}
    for u in live.nonzero()[:, 0].tolist():
        seen, ex = set(), []
        for s, r in zip(v[:, u], i[:, u]):
            q, p = int(f["qi"][r]), int(f["pos"][r])
            if s <= 0 or len(ex) == per:
                break
            if q in seen:
                continue
            seen.add(q)
            t = [pieces[j] for j in split.question(q)]
            ex.append([("".join(t[max(0, p - 30):p])).replace("<sep>", " => "), t[p], ("".join(t[p + 1:p + 13])).replace("<sep>", " => ").replace("<end>", ""), round(float(s), 3)])
        out[u] = ex
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--layers", type=int, nargs="+", default=[5, 1, 8])
    a.add_argument("--no-known", action="store_true")
    a = a.parse_args()
    net, _ = load(S.CKPT, S.DEV)
    split = Split(S.ROOT / "data" / "prepared" / "train")
    ws, _ = S.questions(split, TEST, skip=3_000_000)          # far from the training draw
    f, pieces, digit, word = facts(split, ws)
    K = known(f, pieces, digit, word, split.kinds)
    for L in a.layers:
        H = S.collect(net, ws, L)
        assert len(H["mlp"]) == len(f["cur"]), (len(H["mlp"]), len(f["cur"]))
        cut = len(f["cur"]) // 2
        table = {k: {"share": round(float(y.mean()), 4)} for k, y in K.items()}
        Y = torch.from_numpy(np.stack([y for y in K.values()], 1)).to(S.DEV)
        for site in ("mlp", "resid"):
            X = H[site]
            if not a.no_known:
                R = probe(X, Y.float(), cut)
                for j, k in enumerate(K):
                    table[k][f"{site} one"] = best_f1(X, Y[:, j], cut)
                    table[k][f"{site} probe"] = best_f1(R[:, j:j + 1], Y[:, j], cut)[0]
                del R
            for p in sorted(S.WEIGHTS.glob(f"L{L}_{site}_*.pt")):
                name = p.stem
                if "shuffle" in name or "rotate" in name:
                    continue
                ae = S.load_sae(name)
                r, A, live, best, which = count(name, ae, X, H["mlp"])
                if name.endswith("_4096"):
                    if not a.no_known:
                        for j, k in enumerate(K):
                            table[k][f"{site} feature"] = best_f1(A, Y[:, j], cut)
                    lab, nf = label(A, live, f, pieces, split.kinds)
                    ex = examples(A, live, f, split, pieces)
                    ids = live.nonzero()[:, 0].tolist()
                    feats = [dict(id=u, label=lab[u][0], fit=round(lab[u][1], 3), family=lab[u][2], fires=int((A[:, u] > 0).sum()), strong=int(nf[u]),
                                  neuron=int(which[z]), neuron_corr=round(float(best[z]), 3), examples=ex[u]) for z, u in enumerate(ids)]
                    r["labelled"] = {str(t): sum(x["fit"] >= t for x in feats) for t in (0.9, 0.8, 0.7, 0.5)}
                    (S.OUT / f"features_{name}.json").write_text(json.dumps(feats, ensure_ascii=False))
                (S.OUT / f"count_{name}.json").write_text(json.dumps(r, indent=1))
                print(json.dumps(r), flush=True)
                del A
        if not a.no_known:
            (S.OUT / f"known_L{L}.json").write_text(json.dumps(table, indent=1))
            for k, v in table.items():
                print(f"L{L} {k:45s} {v['share']:.3f} | " + "  ".join(f"{c} {(x[0] if isinstance(x, tuple) else x):.2f}" for c, x in v.items() if c != "share"), flush=True)
        del H; torch.mps.empty_cache()


if __name__ == "__main__":
    main()

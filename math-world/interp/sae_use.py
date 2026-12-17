"""Two checks on the autoencoders of sae.py (learn-ai experiment 5).

  loss   put each autoencoder's rebuilt activations back into the model: how much worse does it read held-out text,
         against leaving that layer at its average? Writes interp/out/sae/loss.json
  sums   which learnt features are there in "What is 4 + 3?" and not in "What is 4+3?", over all 81 single-digit pairs,
         and what happens to the answer when one is taken away or put in? Writes interp/out/sae/sums.json

  .venv-train/bin/python interp/sae_use.py loss sums
"""
import json, sys

import torch
import torch.nn.functional as F


import sae as S  # puts math-world on the path
import model as Mo
from hooks import Lens

LAYERS = (1, 5, 8)


@torch.no_grad()
def loss(L):
    from train import Split
    split = Split(S.ROOT / "data" / "prepared" / "train")
    ws, _ = S.questions(split, 60_000, skip=4_000_000)
    net = L.net

    def score(layer=None, site=None, fn=None):
        h = None
        use = {}
        if fn is not None:
            def swap(m, i, o):
                y = fn(F.gelu(o) if site == "mlp" else o)
                if site == "mlp":                              # the hook sits before GELU, so `down` is given the change instead
                    use["y"] = torch.where(use["rows"], y, F.gelu(o)); return None
                return torch.where(use["rows"], y, o)
            b = net.blocks[layer]
            h = [b.up.register_forward_hook(swap)] if site == "mlp" else [b.register_forward_hook(swap)]
            if site == "mlp":
                h.append(b.down.register_forward_pre_hook(lambda m, i: (use["y"],)))
        tot = n = 0
        for w in ws:
            x, y, doc = (torch.from_numpy(w[k]).to(L.dev) for k in ("x", "y", "doc"))
            use["rows"] = torch.from_numpy(S.rows(w)).to(L.dev)[..., None]
            s = net(x, Mo.doc_mask(doc, False))
            tot += float(F.cross_entropy(s.view(-1, s.shape[-1]), y.view(-1), ignore_index=-1, reduction="sum")); n += int((y >= 0).sum())
        for k in h or []:
            k.remove()
        return tot / n

    clean = score()
    out = {"clean": round(clean, 4)}
    for p in sorted(S.WEIGHTS.glob("L*.pt")):
        name = p.stem
        if "shuffle" in name or "rotate" in name:
            continue
        layer, site = int(name[1]), name.split("_")[1]
        ae = S.load_sae(name)
        avg = score(layer, site, lambda x: ae.mean.expand_as(x))
        got = score(layer, site, ae)
        out[name] = dict(rebuilt=round(got, 4), average=round(avg, 4), kept=round((avg - got) / (avg - clean), 4))
        print(name, out[name], "clean", round(clean, 4), flush=True)
    (S.OUT / "loss.json").write_text(json.dumps(out, indent=1))


@torch.no_grad()
def sums(L):
    pairs = [(a, b) for a in range(1, 10) for b in range(1, 10)]
    text = {"spaced": "What is {} + {}?", "joined": "What is {}+{}?"}
    at = {"spaced": dict(first=4, space1=5, sign=6, space2=7, second=8, mark=9, sep=10), "joined": dict(first=4, sign=5, second=6, mark=7, sep=8)}
    q = {k: [L.encode(v.format(a, b)) for a, b in pairs] for k, v in text.items()}

    def answers(kind, edit=None):
        """Share of pairs answered a + b, and answered 0 + b, by greedy choice."""
        rows = [list(r) for r in q[kind]]; n0 = len(rows[0])
        for _ in range(3):
            g = L.run_ids(rows, edit, keep=()).logits[:, -1].argmax(-1).tolist()
            rows = [r + [x] for r, x in zip(rows, g)]
        said = [L.decode(r[n0:]).split("<end>")[0] for r in rows]
        return round(sum(s == str(a + b) for s, (a, b) in zip(said, pairs)) / 81, 3), round(sum(s == str(b) for s, (a, b) in zip(said, pairs)) / 81, 3)

    out = {"plain": {k: answers(k) for k in q}}
    print("plain (a + b, 0 + b):", out["plain"], flush=True)
    for layer in [l for l in LAYERS if (S.OUT / f"features_L{l}_resid_4096.json").exists()]:
        ae = S.load_sae(f"L{layer}_resid_4096")
        lab = {x["id"]: x for x in json.loads((S.OUT / f"features_L{layer}_resid_4096.json").read_text())}
        say = lambda u: (lab[u]["label"], lab[u]["fit"]) if u in lab else ("never seen firing in the text", 0)
        X = {k: L.run_ids(v, keep=("resid",)).resid[layer] for k, v in q.items()}
        A = {k: ae.feats(x) for k, x in X.items()}
        res = {}

        def edit_at(pos, change):
            def e(site, l, x):
                if site == "resid" and l == layer:
                    x = x.clone(); x[:, pos] += change; return x
            return e

        # spaced question: take one feature away from the space after the first number
        p = at["spaced"]["space1"]; a = A["spaced"][:, p]
        res["space1"] = []
        for u in a.mean(0).topk(12)[1].tolist():
            took = answers("spaced", edit_at(p, -a[:, u:u + 1] * ae.dec[u] * ae.scale))
            res["space1"].append(dict(id=u, label=say(u), pairs_on=round(float((a[:, u] > 0).float().mean()), 2), strength=round(float(a[:, u].mean()), 3), answers_without=took))
        # joined question: move the sign, the second number and the "?" to what they are in the spaced question, feature by feature
        for role in ("sign", "second", "mark"):
            ps, pj = at["spaced"][role], at["joined"][role]
            d = A["spaced"][:, ps] - A["joined"][:, pj]
            whole = answers("joined", edit_at(pj, X["spaced"][:, ps] - X["joined"][:, pj]))
            allf = answers("joined", edit_at(pj, (d @ ae.dec) * ae.scale))
            r = dict(whole_swap=whole, all_features=allf, features=[])
            order = d.abs().mean(0).argsort(descending=True)        # the n features that differ most, together
            r["top_n"] = {n: answers("joined", edit_at(pj, (d[:, order[:n]] @ ae.dec[order[:n]]) * ae.scale)) for n in (2, 5, 10, 20, 50, 100)}
            r["features_differing"] = round(float((d != 0).sum(1).float().mean()), 1)
            for u in d.abs().mean(0).topk(10)[1].tolist():
                r["features"].append(dict(id=u, label=say(u), spaced=round(float(A["spaced"][:, ps, u].mean()), 3), joined=round(float(A["joined"][:, pj, u].mean()), 3),
                                          answers_with=answers("joined", edit_at(pj, d[:, u:u + 1] * ae.dec[u] * ae.scale))))
            res[role] = r
        err = {k: float((ae(X[k][:, 1:]) - X[k][:, 1:]).pow(2).sum() / (X[k][:, 1:] - ae.mean).pow(2).sum()) for k in X}
        res["share_not_rebuilt"] = {k: round(v, 3) for k, v in err.items()}
        out[f"L{layer}"] = res
        print(f"L{layer}", json.dumps(res), flush=True)
    (S.OUT / "sums.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    L = Lens()
    for job in sys.argv[1:] or ["loss", "sums"]:
        {"loss": loss, "sums": sums}[job](L)

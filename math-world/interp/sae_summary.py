"""One table from everything sae.py, sae_count.py and sae_use.py wrote (learn-ai experiment 5).

For the MLP autoencoders it also measures how many neurons each feature's direction is spread over, beside two controls
on layer 5: `shuffle` (each neuron's values dealt out to random pieces, so every neuron is its own feature) and `rotate`
(the same activations turned to random axes, so no feature has a reason to sit on one axis).

  .venv-train/bin/python interp/sae_summary.py      # writes interp/out/sae/summary.json
"""
import json

import torch

import sae as S

out = []
for p in sorted(S.OUT.glob("train_*.json")):
    t = json.loads(p.read_text()); name = p.stem[6:]
    r = {k: t[k] for k in ("layer", "site", "size", "control", "explained", "live", "dead")}
    r["explained"] = round(r["explained"], 3)
    if t["site"] == "mlp":
        s = torch.load(S.WEIGHTS / f"{name}.pt", map_location="cpu", weights_only=False)
        d2 = s["state"]["dec"][s["fires"] >= 5].pow(2)
        spread = 1 / d2.pow(2).sum(1); top = d2.max(1)[0]; n = len(d2)
        half = (d2.sort(1, descending=True)[0].cumsum(1) < 0.5).sum(1) + 1
        r.update(on_one_neuron=round(float((top >= 0.8).float().mean()), 3), over_10_neurons=round(float((spread > 10).float().mean()), 3),
                 over_100_neurons=round(float((spread > 100).float().mean()), 3), median_spread=round(float(spread.median()), 1),
                 neurons_for_half_median=int(half.median()),
                 neurons_with_own_feature=int(torch.unique(d2.argmax(1)[top >= 0.8]).numel()))
    c = S.OUT / f"count_{name}.json"
    if c.exists():
        c = json.loads(c.read_text()); r["match_neuron_0.9"] = c["features_matching_a_neuron"]["0.9"]; r["match_neuron_0.7"] = c["features_matching_a_neuron"]["0.7"]
        r["labelled_0.7"] = c.get("labelled", {}).get("0.7")
    out.append(r)
loss = S.OUT / "loss.json"
if loss.exists():
    l = json.loads(loss.read_text())
    for r in out:
        k = l.get(f"L{r['layer']}_{r['site']}_{r['size']}")
        if k and not r["control"]:
            r["loss_kept"] = k["kept"]
known = {}
for p in sorted(S.OUT.glob("known_L*.json")):
    t = json.loads(p.read_text()); g = lambda x: x[0] if isinstance(x, list) else x
    for site in ("mlp", "resid"):
        row = {}
        for how in ("one", "feature", "probe"):
            v = [g(f[f"{site} {how}"]) for f in t.values()]
            row[how] = dict(mean=round(sum(v) / len(v), 3), at_least_08=sum(x >= 0.8 for x in v), of=len(v))
        known[f"{p.stem[6:]} {site}"] = row
(S.OUT / "summary.json").write_text(json.dumps(dict(autoencoders=out, known_facts=known), indent=1))
for r in out:
    print(json.dumps(r))
for k, v in known.items():
    print(k, json.dumps(v))

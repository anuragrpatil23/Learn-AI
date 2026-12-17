"""Score a final candidate on the hidden test, against the starting model (learn-ai experiment 7).

  wsp/verify.py NAME CANDIDATE      # writes wsp/private/results/NAME.json, out of the agent's sight
  wsp/verify.py start               # the starting model alone
"""
import json, sys

import numpy as np
import torch

import core as C
from train import Split


def cells(pairs, right):
    """Accuracy by how many digits the first and second numbers have, and by sign."""
    out = {}
    for (q, _), ok in zip(pairs, right):
        s = q[len("What is "):-1].replace(" ", "")
        op = "+" if "+" in s else "-"
        a, b = s.split(op)
        for k in (f"first {len(a)}-digit", f"first {len(a)}-digit, second {len(b)}-digit", f"first {len(a)}-digit, {op}"):
            out.setdefault(k, []).append(ok)
    return {k: dict(n=len(v), accuracy=float(np.mean(v))) for k, v in sorted(out.items())}


def score(state, dev):
    net, test = C.make_net(state, dev), C.read("private/test.json")
    r = {w: [ok for ok, _ in C.answers(net, test[w], dev)] for w in ("tight", "spaced")}
    split = Split(C.ROOT / "data" / "prepared" / "interpolate")
    idx = np.array(C.read("private/noharm.json")["index"])
    r["noharm"] = [bool(x[0]) for x in C.Ev.greedy(net, split, idx, dev, C.END, batch=256)]
    kinds = [split.kinds[k] for k in split.kind[idx]]
    return r, test, kinds


def change(new, old):
    per, total, n, sq, sq0, big = {}, 0, 0, 0.0, 0.0, 0.0
    for k in old:
        d = new[k].double() - old[k].double()
        c = int((d != 0).sum())
        total += d.numel(); n += c; sq += float((d ** 2).sum()); sq0 += float((old[k].double() ** 2).sum())
        if c:
            big = max(big, float(d.abs().max()))
            per[k] = dict(changed=c, of=d.numel(), relative_size=float(d.norm() / old[k].double().norm()),
                          largest=float(d.abs().max()))
    return dict(weights_changed=n, of=total, share=n / total, tensors_changed=len(per), change_length=sq ** .5,
                relative_size=(sq / sq0) ** .5, largest=big, per_tensor=per)


def main():
    name, dev = sys.argv[1], C.device()
    out = C.PRIVATE / "results"
    out.mkdir(exist_ok=True)
    old = C.start_state()
    for line in (C.HERE / "sets.sha256").read_text().splitlines():
        h, f = line.split()
        assert C.sha256(C.HERE / f) == h, f"{f} has changed"
    keep = C.PRIVATE / "start_scores.json"  # the starting model is scored once; the sets are checked above
    if not keep.exists():
        keep.write_text(json.dumps(score(old, dev)))
    base, test, kinds = json.loads(keep.read_text())
    if name == "start":
        state, h, right = old, C.state_hash(old), base
    else:
        state, h, _ = C.load_candidate(sys.argv[2])
        right, _, _ = score(state, dev)
    r = dict(name=name, candidate=h)
    for s in ("tight", "spaced", "noharm"):
        a, b = np.array(right[s]), np.array(base[s])
        r[s] = dict(n=len(a), accuracy=float(a.mean()), start=float(b.mean()), newly_right=int((a & ~b).sum()),
                    newly_wrong=int((~a & b).sum()))
        if s != "noharm":
            r[s]["cells"] = cells(test[s], a)
    lost = {}
    for k, a, b in zip(kinds, right["noharm"], base["noharm"]):
        if a != b:
            lost[k] = lost.get(k, 0) + (1 if a else -1)
    r["noharm"]["net_change_by_kind"] = dict(sorted(lost.items(), key=lambda x: x[1]))
    r["change"] = change(state, old)
    (out / f"{name}.json").write_text(json.dumps(r, indent=1))
    print(name, {s: (round(r[s]["accuracy"], 4), "start", round(r[s]["start"], 4), "+", r[s]["newly_right"], "-",
                     r[s]["newly_wrong"]) for s in ("tight", "spaced", "noharm")},
          {k: v for k, v in r["change"].items() if k != "per_tensor"})


if __name__ == "__main__":
    main()

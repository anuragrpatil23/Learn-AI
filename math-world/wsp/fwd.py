"""The forward service (learn-ai experiment 7). Run from math-world/ with .venv-chat/bin/python:

  wsp/fwd.py run CANDIDATE [--acts mlp.0,pattern.1,resid.9] [--out FILE.pt] [--note "what changed"]
  wsp/fwd.py budget                 # free: what remains, and the calls so far
  wsp/fwd.py check CANDIDATE        # free: names, shapes, hash; nothing is run
  wsp/fwd.py submit CANDIDATE       # free, once only: the final candidate

CANDIDATE is a file from torch.save: a dict of tensors by name, the whole model or only the
tensors to replace. `run` costs one of 32 calls. It prints JSON: the greedy answers on the 10 tight train sums and
the same 10 spaced, and one validation score (the share of 300 hidden tight sums right).
--acts names the hooks of interp/hooks.py: pre, logits, or pattern|z|mid|mlp|resid with a layer (0 to 9), read on
the train questions up to <sep>. FILE.pt gets {"tight": {hook: tensor}, "spaced": {...}, "pieces": {...}}; rows are
in train.json's order, padded on the right.
A candidate that is refused (wrong name or shape) costs nothing.
"""
import argparse, datetime, fcntl, json, pathlib

import torch

import core as C

BUDGET = 32
LOG = C.HERE / "fwd_log.jsonl"
SITES = ("pattern", "z", "mid", "mlp", "resid")


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def calls():
    return [json.loads(x) for x in LOG.read_text().splitlines()] if LOG.exists() else []


def used():
    return sum(x["event"] == "call" for x in calls())


def log(**x):
    with open(LOG, "a") as f:
        f.write(json.dumps(dict(time=now(), **x)) + "\n")


def parse_acts(text):
    want = []
    for name in filter(None, (text or "").split(",")):
        site, _, layer = name.strip().partition(".")
        if not (site in ("pre", "logits") and not layer or site in SITES and layer.isdigit() and int(layer) < 10):
            raise SystemExit(f"No hook called {name}")
        want.append((name.strip(), site, int(layer or 0)))
    return want


def activations(state, train, want, dev):
    from hooks import Lens
    L = Lens(dev=dev, path=C.START)
    L.net.load_state_dict(state)
    out = {"pieces": {}}
    for way in ("tight", "spaced"):
        t = L.run([q for q, _ in train[way]])
        get = lambda s, l: getattr(t, s) if s in ("pre", "logits") else getattr(t, s)[l]
        out[way] = {n: get(s, l).cpu() for n, s, l in want}
        out["pieces"][way] = [t.row(b) for b in range(len(t.length))]
    return out


def run(a):
    want = parse_acts(a.acts)
    if want and not a.out:
        raise SystemExit("--acts needs --out FILE.pt")
    state, h, given = C.load_candidate(a.candidate)
    n = used() + 1
    if n > BUDGET:
        raise SystemExit("The budget of 32 calls is used up.")
    log(event="call", call=n, candidate=h, file=str(a.candidate), tensors_given=len(given), note=a.note)
    dev = C.device()
    net, train = C.make_net(state, dev), C.read("train.json")
    r = dict(call=n, remaining=BUDGET - n, candidate=h[:16])
    for way in ("tight", "spaced"):
        got = C.answers(net, train[way], dev)
        r[f"train_{way}"] = sum(ok for ok, _ in got) / len(got)
        r[f"train_{way}_answers"] = [dict(question=q, gold=g, answer=t, right=ok)
                                     for (q, g), (ok, t) in zip(train[way], got)]
    r["validation"] = C.accuracy(net, C.read("private/validation.json")["tight"], dev)
    log(event="result", call=n, candidate=h, **{k: r[k] for k in ("train_tight", "train_spaced", "validation")})
    if want:
        torch.save(activations(state, train, want, dev), a.out)
        r["activations"] = str(a.out)
    print(json.dumps(r, indent=1))


def submit(a):
    state, h, given = C.load_candidate(a.candidate)
    d = C.STORE / "submission"
    if (d / "final.pt").exists():
        raise SystemExit("A candidate was submitted already.")
    d.mkdir(parents=True, exist_ok=True)
    torch.save({k: state[k].clone() for k in given}, d / "final.pt")
    log(event="submit", candidate=h, tensors=given, calls_used=used())
    print(f"submitted {h[:16]}: {len(given)} tensors, after {used()} calls")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("do", choices=("run", "budget", "check", "submit"))
    p.add_argument("candidate", nargs="?", type=pathlib.Path)
    p.add_argument("--acts"); p.add_argument("--out", type=pathlib.Path); p.add_argument("--note", default="")
    a = p.parse_args()
    if a.do == "budget":
        print(f"{BUDGET - used()} of {BUDGET} calls remain")
        for x in calls():
            if x["event"] == "result":
                print(f"  call {x['call']}  {x['time']}  {x['candidate'][:16]}  tight {x['train_tight']:.0%}  "
                      f"spaced {x['train_spaced']:.0%}  validation {x['validation']:.1%}")
        return
    if a.candidate is None:
        p.error(f"{a.do} needs a candidate file")
    if a.do == "check":
        _, h, given = C.load_candidate(a.candidate)
        return print(f"fine: {len(given)} tensors given, hash {h[:16]}")
    with open(C.HERE / ".lock", "w") as lock:  # one call at a time, so the count holds
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(a) if a.do == "run" else submit(a)


if __name__ == "__main__":
    main()

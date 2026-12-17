"""Helpers shared by carry.py and hops.py."""
import json, random, sys
from common import *
random.seed(0); net = get_model(); rows = []
def build(form, P, sg, w="What is ", e="?"):
    s = [ids(w + form.format(a=a, s=sg, b=b) + e) for a, b in P]
    return torch.tensor(s, device=DEV)
def val(a, b, sg): return a + b if sg == "+" else a - b
def answered(seq, vals, patch):     # share whose greedy answer is vals
    A = [[INDEX[c] for c in str(v)] + [END] for v in vals]; m = max(map(len, A)); n = seq.shape[1]
    ans = torch.tensor([a + [END]*(m-len(a)) for a in A], device=DEV); ok = torch.tensor([[i < len(a) for i in range(m)] for a in A], device=DEV)
    lg, _ = run(net, torch.cat([seq, ans], 1), patch)
    return ((lg[:, n-1:-1].argmax(-1) == ans) | ~ok).all(1).float().mean().item()
def put(src, pairs, layer):
    def p(k, l, v):
        if k == "resid" and l == layer:
            v = v.clone()
            for d, s in pairs: v[:, d] = src["resid"][l][:, s]
        return v
    return p

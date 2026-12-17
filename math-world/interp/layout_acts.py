"""Every MLP neuron's activation at every position of about 2,000 test questions (learn-ai experiment 5, the 3D layout).

  .venv-chat/bin/python interp/layout_acts.py      # writes data/interp/layout_acts.npz (not in git), read by layout.py

The questions are the map's (out/map/questions.json), 36 of each kind, with their right answers after <sep>.
"""
import json

import numpy as np

from hooks import Lens, ROOT

PER_KIND = 36
Q = json.loads((ROOT / "interp/out/map/questions.json").read_text())
seen, pick = {}, []
for j, q in enumerate(Q):
    if seen.get(q["kind"], 0) < PER_KIND:
        seen[q["kind"]] = seen.get(q["kind"], 0) + 1
        pick.append(j)
pick.sort(key=lambda j: len(Q[j]["pieces"]))
L = Lens()
acts, at = [], []
for s in range(0, len(pick), 32):
    b = pick[s:s + 32]
    t = L.run_ids([[L.index[p] for p in Q[j]["pieces"]] for j in b], keep=("mlp",))
    for r, j in enumerate(b):
        n = len(Q[j]["pieces"])
        acts.append(np.concatenate([m[r, :n].half().cpu().numpy() for m in t.mlp], 1))   # n x 20480, layer by layer
        at += [(j, p) for p in range(n)]
out = ROOT / "data/interp"
out.mkdir(exist_ok=True)
np.savez(out / "layout_acts.npz", acts=np.concatenate(acts), at=np.array(at, np.int32))
print(len(pick), "questions,", len(at), "positions")

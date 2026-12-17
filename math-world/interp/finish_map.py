"""Join the two halves of the head map, check neuron examples against the model, print a digest (learn-ai experiment 5)."""
import json, random
from hooks import Lens, ROOT
OUT = ROOT / "interp/out/map"
heads, cut = json.loads((OUT / "heads.json").read_text()), json.loads((OUT / "head_cutout.json").read_text())
by = {(c["layer"], c["head"]): c for c in cut["heads"]}
for h in heads:
    h.update(by[h["layer"], h["head"]])
(OUT / "heads.json").write_text(json.dumps(heads, indent=1))
Q, N = json.loads((OUT / "questions.json").read_text()), json.loads((OUT / "neurons.json").read_text())
L = Lens()
worst = 0
R = random.Random(0)
for n in R.sample([x for x in N if x["max"] > 0.1], 60):
    e = R.choice(n["top_examples"])
    p = Q[e["q"]]["pieces"]
    a = float(L.run_ids([[L.index[x] for x in p]], keep=("mlp",)).mlp[n["layer"]][0, e["pos"], n["index"]])
    assert p[e["pos"]] == e["piece"]
    worst = max(worst, abs(a - e["act"]))
print("60 examples recomputed; largest difference", round(worst, 4), "|", len(Q), "questions,", len(N), "neurons")

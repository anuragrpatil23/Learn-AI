"""At a snapshot: every kind against the snapshot before, the spellings, the pools, then the fixed questions."""
import json, os, pathlib, sys
R = pathlib.Path(os.environ["RUN"]); sys.path.insert(0, str(R))
done = sorted((R / "snaps").glob("*/done")); m = [json.loads((d.parent / "measure.json").read_text()) for d in done[-2:]]
b, a = m[-1], m[0] if len(m) > 1 else None
print("step", b["step"], f"{b['share']:.1%}", b["all_kinds"], "before:", a and a["all_kinds"]["accuracy"], "pools", b["pools"])
row = [(v["accuracy"], v["accuracy"] - (a["by_kind"][k]["accuracy"] if a else 0), k) for k, v in b["by_kind"].items()]
print("; ".join(f"{k.split('__')[1]} {x:.2f}" + (f" ({d:+.2f})" if a else "") for x, d, k in sorted(row)))
print("spellings:", "; ".join(f"{k} {v:.2f}" for k, v in b["spacing"].items()))
rows = [json.loads(l) for l in open(R / "train_log.jsonl")]
print("speed", sum(r["pieces_per_s"] for r in rows[-100:]) / len(rows[-100:]), "minutes", rows[-1]["minutes"], "loss", sum(r["loss"] for r in rows[-100:]) / len(rows[-100:]))
old = {}
f = R / "fresh" / "results.jsonl"
if f.exists():
    for l in f.read_text().splitlines():
        x = json.loads(l)
        if "chain: 2 numbers" in x["asked"] and x["step"] < b["step"]: old = {k: x["right"].get(k, 0) / n for k, n in x["asked"].items()}
import io, contextlib
from judge import judge
s = io.StringIO()
with contextlib.redirect_stdout(s): judge(str(R), b["step"], os.environ["KEYS"])
for line in s.getvalue().splitlines():
    k = next((k for k in old if f"  {k}   " in line), None)
    print((f"was {old[k]:.2f} " if k else "") + line[:170])
from judge2 import judge2
judge2(str(R), b["step"], os.environ["KEYS"])
from judge3 import judge3
judge3(str(R), b["step"], os.environ["KEYS"])
from judge4 import judge4
judge4(str(R), b["step"], os.environ["KEYS"])
from judge5 import judge5
judge5(str(R), b["step"], os.environ["KEYS"])

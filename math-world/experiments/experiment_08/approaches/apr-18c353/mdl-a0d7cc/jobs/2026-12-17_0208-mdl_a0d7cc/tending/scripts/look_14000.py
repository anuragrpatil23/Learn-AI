"""Wait for each later snapshot and print what changed since the one before."""
import json, os, pathlib, time
R = pathlib.Path(os.environ["RUN"])
t = time.time()
done = sorted((R / "snaps").glob("*/done"))
m = [json.loads((d.parent / "measure.json").read_text()) for d in done]
for a in m:
    print(a["step"], a["all_kinds"], a["pools"], {k: a["by_kind"][k]["accuracy"] for k in ("arithmetic__add_or_sub", "arithmetic__add_sub_multiple", "numbers__place_value", "arithmetic__mixed")},
          "easy long sums", a["by_cell"]["arithmetic__add_sub_multiple|easy"]["accuracy"])
    print("   spacing", a["spacing"])
if len(m) > 1:
    a, b = m[-2]["by_kind"], m[-1]["by_kind"]
    k = sorted(a, key=lambda k: b[k]["accuracy"] - a[k]["accuracy"])
    for x in k[:6] + k[-8:]:
        print(f"{b[x]['accuracy'] - a[x]['accuracy']:+.3f} to {b[x]['accuracy']:.3f} {x}")
r = json.loads((done[-1].parent / "replies.json").read_text())
for x in r["arithmetic__add_sub_multiple"][:8] + r["spacing"][:6]:
    print("  ", x["q"], "| right", x["answer"], "| wrote", x["model"])

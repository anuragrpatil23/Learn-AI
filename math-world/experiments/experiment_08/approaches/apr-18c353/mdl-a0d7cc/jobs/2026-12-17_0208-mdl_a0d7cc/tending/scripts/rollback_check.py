"""Did the rollback put the weights back to snapshot 7,000? Compares the weights soon after it with both snapshots."""
import os, pathlib, time, torch
R = pathlib.Path(os.environ["RUN"])
f = R / "edits" / "005-after.pt"
for _ in range(60):
    if f.exists(): break
    time.sleep(1)
time.sleep(2)
now = torch.load(R / "edits" / "005-before.pt", map_location="cpu")
for s in ("0007000", "0010500"):
    w = torch.load(R / "snaps" / s / "weights.pt", map_location="cpu", weights_only=False)["model"]
    d = sum(float((now[n].float() - w[n].float()).norm()) ** 2 for n in w) ** 0.5
    size = sum(float(w[n].float().norm()) ** 2 for n in w) ** 0.5
    print(f"distance from snapshot {s}: {d:.3f} (its length {size:.1f})")

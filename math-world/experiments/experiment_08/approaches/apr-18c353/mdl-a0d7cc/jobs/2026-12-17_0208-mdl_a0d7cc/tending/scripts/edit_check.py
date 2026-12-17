"""Did instruction 3's edit change only blocks.9.down.weight, by 2%?"""
import os, pathlib, time, torch
E = pathlib.Path(os.environ["RUN"]) / "edits"
for _ in range(40):
    if (E / "003-after.pt").exists(): break
    time.sleep(1)
time.sleep(2)
a, b = (torch.load(E / f"003-{w}.pt", map_location="cpu") for w in ("before", "after"))
for n in a:
    if not torch.equal(a[n], b[n]):
        print(n, "changed; size ratio after/before", float(b[n].norm() / a[n].norm()), "largest gap from 1.02 x before", float((b[n] - 1.02 * a[n]).abs().max()))
print(len(a), "tensors compared")

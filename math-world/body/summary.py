"""One body against the others, in short (learn-ai experiment 6): python summary.py qwen-4b. Run table.py first."""
import json, pathlib, sys
H = pathlib.Path(__file__).resolve().parent
T = json.loads((H / "out/table.json").read_text())
Q = json.loads((H / "questions.json").read_text())["questions"]
me, B, S = sys.argv[1], list(T), ("a + b", "a+b", "a +b", "a+ b")
g = lambda b, k: T[b].get(k, float("nan"))
print(B)
for k in T[me]:
    if k.startswith(("length", "stopped")) or "mean of" in k:
        print(k.ljust(40), *(f"{g(b, k):.3f}" for b in B))
for st in ("words", "spaced", "tight"):
    for op in "+-*/":
        for d in (1, 2):
            if (k := f"{st} | {op} | {d}") and f"spacing | {k} | a+b" in T[me]:
                print(k, "right", [g(me, f"spacing | {k} | {s}") for s in S], "drops", max(g(me, f"drops first | {k} | {s}") for s in S),
                      *(["whole", [g(me, f"division, whole answers only | {k} | {s}") for s in S]] if op == "/" else []))
print("below 1:", [(k, v) for k, v in T[me].items() if k.startswith(("digits", "app")) and v < 1])
dm = [k for k in T[me] if k.startswith(("interpolate |", "extrapolate |"))]
print("beats our 30M:", [(k, g("maths-30m", k), g(me, k)) for k in dm if g(me, k) > g("maths-30m", k)])
n = 0
for f in sorted((H / "out" / me).glob("spacing.*.json")):
    for r in json.loads(f.read_text()):
        q = Q[r["id"]]
        if q["kind"] != "/" and not r["right"] and (n := n + 1) <= 25:
            print("  wrong:", q["style"], repr(q["q"]), q["a"], repr(r["reply"][:30]))
print(n, "wrong in all on +, - and *")

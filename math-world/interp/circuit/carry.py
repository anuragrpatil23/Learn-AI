"""Which piece carries the first number to the end mark? Swap one piece's state for the same piece's state in a
sum with another first number, and see whether the answer follows. Then, give "4+3" the missing space's state."""
from carry_lib import *
# parts run on their own, side by side: "4 + 3", "15 + 3", "15+3" or pieces
PART = sys.argv[1]
forms = {"4 + 3": ("{a} {s} {b}", 1, {"first": [4], "space 1": [5], "sign": [6], "space 2": [7], "second": [8], "end mark": [9], "sep": [10]}),
         "15 + 3": ("{a} {s} {b}", 2, {"first": [4, 5], "space 1": [6], "sign": [7], "space 2": [8], "second": [9], "end mark": [10], "sep": [11]}),
         "15+3": ("{a}{s}{b}", 2, {"first": [4, 5], "sign": [6], "second": [7], "end mark": [8], "sep": [9]})}
for name, (form, da, pos) in forms.items():
    if name != PART: continue
    random.seed(0)
    print(f"\n{name}: share whose answer follows the swapped-in first number\nlayer " + "".join(f"{p:>10}" for p in pos))
    sets = []
    for sg in "+-" if name != "15+3" else "+":
        A = list(range(1, 10)) if da == 1 else list(range(11, 100))
        P = [(a, b) for a in A for b in range(1, 10)]; P = P if len(P) < 200 else random.sample(P, 300)
        seq = build(form, P, sg); y = greedy(net, ["What is " + form.format(a=a, s=sg, b=b) + "?" for a, b in P])
        Q = [(random.choice([x for x in A if x != a]), b) for a, b in P]
        y2 = greedy(net, ["What is " + form.format(a=a, s=sg, b=b) + "?" for a, b in Q])
        good = [i for i in range(len(P)) if y[i] == str(val(*P[i], sg)) and y2[i] == str(val(*Q[i], sg))]
        P, Q = [P[i] for i in good], [Q[i] for i in good]
        sets.append((sg, P, Q, build(form, P, sg), run(net, build(form, Q, sg), keep=True)[1]))
    for l in range(0, 10):
        r = {}
        for p, ix in pos.items():
            s = [answered(S, [val(*q, sg) for q in Q], put(c, [(i, i) for i in ix], l)) for sg, P, Q, S, c in sets]
            r[p] = round(sum(x*len(t[1]) for x, t in zip(s, sets))/sum(len(t[1]) for t in sets), 3)
        rows.append(dict(test="swap first number", form=name, layer=l, n=sum(len(t[1]) for t in sets), **r)); print(f"{l:<6}" + "".join(f"{x:>10.2f}" for x in r.values()))
if PART == "pieces":
    P = [(a, b) for a in range(1, 10) for b in range(1, 10)]
    print("\n4+3, state of one piece replaced by a piece of 4 + 3: share right\nlayer   4<-space1  4<-4  sign<-space1  sign<-sign")
    for l in range(0, 8):
        r = {"4<-space 1": 0, "4<-4": 0, "sign<-space 1": 0, "sign<-sign": 0}
        for sg in "+-":
            T = build("{a}{s}{b}", P, sg); c = run(net, build("{a} {s} {b}", P, sg), keep=True)[1]
            for k, pr in zip(r, ([(4, 5)], [(4, 4)], [(5, 5)], [(5, 6)])): r[k] += answered(T, [val(*p, sg) for p in P], put(c, pr, l))/2
        rows.append(dict(test="give 4+3 a piece of 4 + 3", layer=l, **{k: round(v, 3) for k, v in r.items()})); print(l, *[f"{v:>10.2f}" for v in r.values()])
    # one space only: swap states between "4 +3" (works) and "4+ 3" (fails), same length, places 5 and 6
    print("\n4+ 3 given places from 4 +3, and the other way: share right\nlayer  place5 place6 | place5 place6")
    for l in range(0, 8):
        r = [0]*4
        for sg in "+-":
            a, b = build("{a}{s} {b}", P, sg), build("{a} {s}{b}", P, sg); ca, cb = run(net, a, keep=True)[1], run(net, b, keep=True)[1]
            for i, (S, c, p) in enumerate(((a, cb, 5), (a, cb, 6), (b, ca, 5), (b, ca, 6))): r[i] += answered(S, [val(*p_, sg) for p_ in P], put(c, [(p, p)], l))/2
        rows.append(dict(test="one-space forms swapped", layer=l, **dict(zip(("into 4+ 3, place 5", "into 4+ 3, place 6", "into 4 +3, place 5", "into 4 +3, place 6"), [round(x, 3) for x in r])))); print(l, *[f"{v:6.2f}" for v in r])
(OUT/("carry_" + PART.replace(" ", "_") + ".json")).write_text(json.dumps(rows, indent=1))

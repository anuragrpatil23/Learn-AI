import sys; sys.path[:0]=['interp','experiments/experiment_07/agent']
from ask import *
pr=[(a,b) for a in range(2,10) for b in range(1,10) if a+b<10]
digit=torch.tensor([L.index[str(a+b)] for a,b in pr],device=L.dev)
qs=[f"What is {a}+{b}?" for a,b in pr]; bad=L.run(qs)
score=lambda t: float((t.logits[:,8].argmax(-1)==digit).float().mean())
G={"4 + 3":([0,1,2,3,4,6,8,9,10],L.run([f"What is {a} + {b}?" for a,b in pr])),"4 +3":([0,1,2,3,4,6,7,8,9],L.run([f"What is {a} +{b}?" for a,b in pr]))}
for l in range(4):
    for h in range(8):
        s=f"L{l}H{h} '?' looks at: tight "+" ".join(f"{bad.pieces[j]}:{float(bad.pattern[l][:,h,7,j].mean()):.2f}" for j in range(8) if bad.pattern[l][:,h,7,j].mean()>.08)
        for n,(al,g) in G.items(): s+=f" || {n} "+" ".join(f"{j}{g.pieces[j]}:{float(g.pattern[l][:,h,al[7],j].mean()):.2f}" for j in range(al[7]+1) if g.pattern[l][:,h,al[7],j].mean()>.08)
        print(s)
print("\npatch one head output at '?' (z), all heads, and mlp at '?'")
for n,(al,g) in G.items():
    for l in range(4):
        r=[]
        for what in list(range(8))+["allheads","mlp"]:
            def ed(site,layer,x):
                if layer!=l: return
                if site=="z" and what!="mlp":
                    x=x.clone()
                    if what=="allheads": x[:,7]=g.z[l][:,al[7]]
                    else: x[:,7,what]=g.z[l][:,al[7],what]
                    return x
                if site=="mlp" and what=="mlp": x=x.clone(); x[:,7]=g.mlp[l][:,al[7]]; return x
            r.append(f"{what}:{score(L.run(qs,edit=ed,keep=())):.2f}")
        print(n,"layer",l,r,flush=True)

import sys,json; sys.path.insert(0,'rl')
import problems as Pr, numpy as np
K="arithmetic__add_sub_multiple"; src=Pr.StandIn()
L=Pr.Levels([K],src.top,hold=True)
ex={d["question"] for n in("interpolate","extrapolate") for d in Pr.read_set(n)}
f=Pr.Feed(src,L,[K],256,1234,ex)
seen={p["question"] for s in range(300) for p in f._make(s,{K:1})}
out={d["question"]:d for l in (1,2) for d in src.generate(K,l,3000,99+l) if d["question"] not in seen and d["question"] not in ex}
n={}
for l in (1,2):
    rows=[d for d in src.generate(K,l,3000,99+l) if d["question"] not in seen and d["question"] not in ex]
    rows=list({d["question"]:d for d in rows}.values())[:1500]
    open(f"{sys.argv[1]}/rl/fresh{l}.jsonl","w").write("\n".join(map(json.dumps,rows)))
    n[l]=len(rows)
print("trained on",len(seen),"distinct; fresh",n)

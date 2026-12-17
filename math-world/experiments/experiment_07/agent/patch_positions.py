import sys; sys.path[:0]=['interp','experiments/experiment_07/agent']
from ask import *
pr=[(a,b) for a in range(2,10) for b in range(1,10) if a+b<10]
digit=torch.tensor([L.index[str(a+b)] for a,b in pr],device=L.dev); sec=torch.tensor([L.index[str(b)] for a,b in pr],device=L.dev)
bad=L.run([f"What is {a}+{b}?" for a,b in pr]); N=len(pr)
def score(t):
    l=t.logits[:,bad.length[0]-1]; return float((l.argmax(-1)==digit).float().mean())
print("pieces",bad.pieces,"base",score(bad))
for name,tm,al in [("4 +3","What is {} +{}?",[0,1,2,3,4,6,7,8,9]),("4+ 3","What is {}+ {}?",[0,1,2,3,4,5,7,8,9]),("4 + 3","What is {} + {}?",[0,1,2,3,4,6,8,9,10])]:
    good=L.run([tm.format(a,b) for a,b in pr])
    print("patch residual from",name,"| rows: layer after which; cols: 4 + 3 ? sep")
    for l in range(10):
        r=[]
        for p in range(4,9):
            def ed(site,layer,x):
                if site=="resid" and layer==l:
                    x=x.clone(); x[:,p]=good.resid[l][:,al[p]]; return x
            r.append(score(L.run([f"What is {a}+{b}?" for a,b in pr],edit=ed,keep=())))
        print(l,[f"{v:.2f}" for v in r],flush=True)

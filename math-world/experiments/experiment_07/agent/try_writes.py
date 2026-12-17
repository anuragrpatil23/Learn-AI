from lib import *
l=int(sys.argv[1])
fit=[(a,b) for a in (2,5,8,13,47,61) for b in (1,4,7,12,35)]
M={}
for s in "+-":
    i=torch.arange(len(fit)); n=[len(str(a))+4 for a,b in fit]; m=[len(str(b)) for a,b in fit]
    T=L.run([f"What is {a}{s}{b}?" for a,b in fit]); P=L.run([f"What is {a} {s}{b}?" for a,b in fit]); Q=L.run([f"What is {a} {s} {b}?" for a,b in fit])
    R=lambda t,p: t.resid[l][i,p]
    add=lambda p,k:[x+k for x in p]
    M[s]=dict(space=(R(P,n)-R(T,n)).mean(0), space2=(R(Q,n)-R(T,n)).mean(0), sign=(R(P,add(n,1))-R(T,n)).mean(0),
      first=(R(P,add(n,2))-R(T,add(n,1))).mean(0), end=(R(P,[a+b+2 for a,b in zip(n,m)])-R(T,[a+b+1 for a,b in zip(n,m)])).mean(0))
cur=[None]; orig=L._forward
def fw(ids,length,edit,keep): cur[0]=ids; return orig(ids,length,edit,keep)
L._forward=fw
END_=torch.tensor([L.index['?'],L.index['.']],device=L.dev)
def ed_for(w):
    def ed(site,layer,x):
        if site!="resid" or layer!=l: return
        ids=cur[0]; g=gate(ids); x=x.clone()
        first=torch.zeros_like(g); first[:,1:]=g[:,:-1]
        end=torch.isin(ids,END_)&(g.cumsum(1)>0)
        for s in "+-":
            row=((ids==L.index[s])&g).any(1,keepdim=True)
            for k,c in w.items():
                pos={"first":first,"end":end}.get(k,g)&row
                x[pos]+=c*M[s][k]
        return x
    return ed
for w in [dict(space=1),dict(space2=1),dict(space=.5,sign=.5),dict(space=.7,sign=.7),dict(space=1,sign=1),dict(space=1,sign=.5),dict(space=1,first=1),dict(space=1,end=1),dict(space=1,first=1,end=1),dict(first=1,end=1),dict(space=.7,sign=.7,first=1),dict(space=.7,sign=.7,first=1,end=1),dict(space=1.5,sign=1)]:
    r=table(ed_for(w)); print(l,w,f"mean {sum(r.values())/len(r):.2f} |",show(r),flush=True)

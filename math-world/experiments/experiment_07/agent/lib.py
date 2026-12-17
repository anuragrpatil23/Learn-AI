import sys, random; sys.path[:0]=['interp','experiments/experiment_07/agent']
from ask import *
rng=random.Random(5)
def pairs(da,db,n):
    lo=lambda d:1 if d==1 else 10**(d-1)
    A=[(a,b) for a in range(lo(da),10**da) for b in range(lo(db),10**db)] if da+db<4 else [(rng.randrange(lo(da),10**da),rng.randrange(lo(db),10**db)) for _ in range(n)]
    return A if len(A)<=n else rng.sample(A,n)
FORMS=["What is {}?","Calculate {}.","Work out {}.","What is the value of {}?"]
SETS={}
for da,db in [(1,1),(2,1),(1,2),(2,2),(3,1)]:
    for s in "+-":
        P=pairs(da,db,48)
        SETS[f"{da}x{db}{s}"]=[(FORMS[i%4] if i%2 else FORMS[0],a,b,s,str(a+b if s=='+' else a-b)) for i,(a,b) in enumerate(P)]
def q(x,sp): f,a,b,s,_=x; return f.format(f"{a}{sp}{s}{sp}{b}")
DIG=torch.tensor([L.index[str(d)] for d in range(10)],device=L.dev)
PM=torch.tensor([L.index['+'],L.index['-']],device=L.dev)
def gate(ids): # sign directly after a digit
    g=torch.zeros_like(ids,dtype=torch.bool); g[:,1:]=torch.isin(ids[:,1:],PM)&torch.isin(ids[:,:-1],DIG); return g
def table(edit=None,sp="",mk=None,sets=None):
    r={}
    for k,v in SETS.items():
        if sets and k not in sets: continue
        g=gen([q(x,sp) for x in v],edit,n=5); r[k]=sum(a==x[4] for a,x in zip(g,v))/len(v)
    return r
show=lambda r:" ".join(f"{k}:{v:.2f}" for k,v in r.items())

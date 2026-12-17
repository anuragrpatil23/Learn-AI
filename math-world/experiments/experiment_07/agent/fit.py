from lib import *
held={(x[1],x[2]) for v in SETS.values() for x in v}
r2=random.Random(11); num=lambda: r2.randrange(1,10) if r2.random()<.5 else r2.randrange(10,100)
FIT=[]
while len(FIT)<700:
    a,b=num(),num()
    if (a,b) in held and not(a<10 and b<10 and r2.random()<.35): continue
    FIT.append((FORMS[r2.randrange(4)] if r2.random()<.5 else FORMS[0],a,b,r2.choice("+-"),None))
for da,db in [(1,1),(2,1),(1,2),(2,2)]:
    for sg in "+-":
        PP=pairs(da,db,96); SETS[f"neg{da}x{db}{sg}"]=[("What is -{}?",a,b,sg,str(b-a if sg=="+" else -a-b)) for a,b in PP[:40]]
held|={(x[1],x[2]) for k,v in SETS.items() if k[:3]=="neg" for x in v}
while len(FIT)<1000:
    a,b=num(),num()
    if (a,b) in held and not(a<10 and b<10 and r2.random()<.35): continue
    FIT.append(("What is -{}?",a,b,r2.choice("+-"),None))
DS=set(DIG.tolist()); SPC=L.index[" "]
TI=[L.encode(q(x,"")) for x in FIT]; SP=[L.encode(q(x," ")) for x in FIT]
SG=set(PM.tolist()); EN={L.index['?'],L.index['.']}
sp=[next(i for i,t in enumerate(r) if t in SG and r[i-1] in DS) for r in TI]; ss=[next(i for i,t in enumerate(r) if t in SG and r[i-1]==SPC and r[i+1]==SPC) for r in SP]
N=len(FIT); I=torch.arange(N,device=L.dev); T_=lambda p:torch.tensor(p,device=L.dev)
POS={"sign":(T_(sp),T_([i-1 for i in ss])),"end":(T_([len(r)-2 for r in TI]),T_([len(r)-2 for r in SP])),"first":(T_([i+1 for i in sp]),T_([i+2 for i in ss])),"sep":(T_([len(r)-1 for r in TI]),T_([len(r)-1 for r in SP]))}
ENDT=torch.tensor(sorted(EN),device=L.dev)
BARE=torch.cat([DIG,PM])
def roles(ids,role):
    g=gate(ids)&~torch.isin(ids[:,:1],BARE)
    if role=="sign": return g
    if role=="first": f=torch.zeros_like(g); f[:,1:]=g[:,:-1]; return f
    c=g.cumsum(1)>0
    return (torch.isin(ids,ENDT) if role=="end" else ids==SEP)&c
cur=[None]; orig=L._forward
def fw(ids,length,edit,keep): cur[0]=ids; return orig(ids,length,edit,keep)
L._forward=fw
def editor(E):
    st={}
    def ed(site,l,x):
        if site=="mid": st["m"]=x; return
        if site=="resid":
            for (ll,role,W) in E:
                if ll==l:
                    p=roles(cur[0],role); x=x.clone(); f=L.net.blocks[l].n2(st["m"])[p]
                    x[p]+=torch.cat([f,torch.ones(len(f),1,device=L.dev)],1)@W
            return x
    return ed
good=L.run_ids(SP)
def fit(E,l,role,rank,lam=30.,tgt=None):
    t=L.run_ids(TI,editor(E)); a,b=POS[role]
    X=torch.cat([L.net.blocks[l].n2(t.mid[l])[I,a],torch.ones(N,1,device=L.dev)],1).cpu().double()
    Y=(good.resid[l if tgt is None else tgt][I,b]-t.resid[l][I,a]).cpu().double()
    xm,ym=X.mean(0),Y.mean(0); Xc=X-xm
    if rank==0: W=torch.zeros(513,512).double(); W[512]=ym
    else:
        W=torch.linalg.solve(Xc.T@Xc+lam*torch.eye(513).double(),Xc.T@(Y-ym))
        _,_,V=torch.linalg.svd(Xc@W,full_matrices=False); V=V[:rank]; W=W@V.T@V; W[512]=ym-xm[:512]@W[:512]
    return (l,role,W.float().to(L.dev))
def build(plan,**k):
    E=[]
    for p in plan: E.append(fit(E,*p[:3],tgt=p[3] if len(p)>3 else None,**k))
    return E
def rep(name,E):
    r=table(editor(E)); print(f"{name:60s} mean {sum(r.values())/len(r):.3f} |",show(r),flush=True); return r

from fit import *
from corpus import corpus
def flat(ids,length,x): # real positions only
    m=torch.arange(ids.shape[1],device=L.dev)[None]<torch.tensor(length,device=L.dev)[:,None]; return x[m],m
RNK=(int(sys.argv[1]),int(sys.argv[2])); ENDL=int(sys.argv[3]); NAME=sys.argv[4]
COR=corpus(98*14,1); 
# pieces after <sep> too: the model's own answers are appended, so the gate is told to stay shut there
ans=sum([gen(COR[i:i+343],n=12) for i in range(0,len(COR),343)],[])
enc=[]
for c,a in zip(COR,ans): enc.append(L.encode(c)+[L.index[p] for p in Me.cut(a,"",L.words)] if a else L.encode(c))
rb=random.Random(3)
def barely(r,n):
    o=[]
    for i in range(n):
        x,y=[str(r.randrange(1,10)) if r.random()<.4 else str(r.randrange(10,1000)) for _ in "ab"]
        if i%3==1: x=x+"."+str(r.randrange(1,100))
        if i%3==2: y="0."+str(r.randrange(1,1000))
        o.append(("-" if r.random()<.4 else "")+x+("+" if r.random()<.8 else "-")+y)
    return o
bare=barely(rb,500)
enc+=[L.encode(b) for b in bare]
net=L.net; orig_sd={k:v.clone() for k,v in net.state_dict().items()}; used={}
BIG=12.
def install(l,role,rank,tgt=None):
    b=net.blocks[l]
    # the state needed, from the model as edited so far
    t=L.run_ids(TI); a,p=POS[role]
    Xon=b.n2(t.mid[l])[I,a]; Y=good.resid[l][I,p]-t.resid[l][I,a]
    (_,_,W)=fit([],l,role,rank)
    # gate: +BIG at the place, -BIG everywhere else; ridge, repeated with more weight on the worst places
    neg=[];act=0
    for k in range(0,len(enc),300):
        tt=L.run_ids(enc[k:k+300]); f,m=flat(tt.ids,tt.length,b.n2(tt.mid[l])); on=roles(tt.ids,role)[m]
        neg.append(f[~on]); act=torch.maximum(act*torch.ones(2048,device=L.dev) if k==0 else act,flat(tt.ids,tt.length,tt.mlp[l])[0].abs().max(0).values)
    f,m=flat(t.ids,t.length,b.n2(t.mid[l])); on=roles(t.ids,role)[m]; neg.append(f[~on]); act=torch.maximum(act,flat(t.ids,t.length,t.mlp[l])[0].abs().max(0).values)
    neg=torch.cat(neg).cpu().double(); pos=Xon.cpu().double()
    X=torch.cat([pos,neg]); y=torch.cat([torch.full((len(pos),),BIG),torch.full((len(neg),),-BIG)]).double(); w=torch.cat([torch.full((len(pos),),len(neg)/len(pos)/4),torch.ones(len(neg))]).double()
    for it in range(40):
        g=torch.linalg.solve((X*w[:,None]).T@X+1e-1*torch.eye(512).double(),(X*w[:,None]).T@y); s=X@g
        bad=torch.where(y>0,s<BIG-2,s>-6); w=torch.where(bad,w*1.6,w)
        y=torch.where(y<0,torch.minimum(s,torch.full_like(s,-BIG+2)),y) # further shut than asked is fine
    s=X@g; print(f"gate L{l} {role}: on min {s[:len(pos)].min():.2f} max {s[:len(pos)].max():.2f} | off max {s[len(pos):].max():.2f}, off above -4: {int((s[len(pos):]>-4).sum())} of {len(neg)} | gate norm {g.norm():.1f}")
    # neurons: one for the constant, one per direction
    free=act.argsort(); free=[int(i) for i in free if int(i) not in used.get(l,[])][:rank+1]; used.setdefault(l,[]).extend(free)
    M=W[:512].cpu().double(); U,Sg,V=torch.linalg.svd(M,full_matrices=False); up=[g]
    for j in range(rank):
        u=U[:,j]; u=u*(2.0/(pos@u-(pos@u).mean()).std()); up.append(g+u)
    up=torch.stack(up).float().to(L.dev)
    A=F.gelu(Xon@up.T).cpu().double(); olda=t.mlp[l][I,a][:,free].cpu().double()@orig_sd[f"blocks.{l}.down.weight"][:,free].T.cpu().double()
    Yt=Y.cpu().double()+olda
    D=torch.linalg.solve(A.T@A+1e-2*torch.eye(rank+1).double(),A.T@Yt)
    b.up.weight.data[free]=up; b.down.weight.data[:,free]=D.T.float().to(L.dev)
    print(f"  L{l} neurons {free}, their old largest activation {[round(float(act[i]),3) for i in free]}, down norms {[round(float(x),2) for x in D.norm(dim=1)]}",flush=True)
install(1,"sign",RNK[0]); install(ENDL,"end",RNK[1])
r=rep(NAME,[]); print("spaced lowest",min(table(sp=" ").values()))
bt=barely(random.Random(909),600); btA=gen(bt,n=9)
new={k:v.clone() for k,v in net.state_dict().items()}
test=corpus(98*8,77); A=sum([gen(test[i:i+392],n=12) for i in (0,392)],[]); net.load_state_dict(orig_sd); btB=gen(bt,n=9); B=sum([gen(test[i:i+392],n=12) for i in (0,392)],[])
d=[(q_,o,n_) for q_,o,n_ in zip(test,B,A) if o!=n_]; print(f"other questions with a changed answer: {len(d)} of {len(test)}",d[:12])
from fractions import Fraction
import re
def val(x):
    m=re.fullmatch(r"(-?[\d.]+)([+-])([\d.]+)",x); p,o,q_=m.groups(); return Fraction(p)+(1 if o=="+" else -1)*Fraction(q_)
def ok(x,y):
    try: return Fraction(y)==val(x)
    except Exception: return False
print("bare tight sums, 600: right before",sum(ok(x,y) for x,y in zip(bt,btB)),"after",sum(ok(x,y) for x,y in zip(bt,btA)),"changed",sum(x!=y for x,y in zip(btA,btB)))
ch={k:v.cpu() for k,v in new.items() if not torch.equal(v,orig_sd[k])}; torch.save(ch,f"data/wsp/{NAME}.pt"); print("changed",{k:int((v!=orig_sd[k].cpu()).sum()) for k,v in ch.items()})

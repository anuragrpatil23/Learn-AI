from lib import *
from corpus import corpus
seed=int(sys.argv[1]); C=torch.load("data/wsp/m48_2.pt"); base={k:v.clone() for k,v in L.net.state_dict().items()}
k=int(sys.argv[2]); Q=corpus(98*20,seed)[k::2]; Q.sort(key=len); ids=[L.encode(x) for x in Q]
def run(): return sum([gen(Q[i:i+140],n=12) for i in range(0,len(Q),140)],[])
def lp(R): 
    o=[]
    for i in range(0,len(R),140):
        t=L.run_ids(R[i:i+140],keep=()); s=t.logits.log_softmax(-1); o+=[s[j,n:t.length[j]].cpu() for j,n in enumerate(map(len,ids[i:i+140]))] if 0 else [s[j,len(ids[i+j])-1:t.length[j]].cpu() for j in range(len(R[i:i+140]))]
    return o
B=run(); R=[a+[L.index[p] for p in Me.cut(b,"",L.words)] if b else a for a,b in zip(ids,B)]; lb=lp(R)
L.net.load_state_dict({**base,**C}); A=run(); la=lp(R)
d=[(x,o,n) for x,o,n in zip(Q,B,A) if o!=n]; kl=torch.tensor([float((p.exp()*(p-n)).sum(-1).max()) for p,n in zip(lb,la)])
print("seed",seed,"changed",len(d),"of",len(Q),d,"KL median %.1e 99%% %.1e max %.1e"%(kl.median(),kl.quantile(.99),kl.max()))

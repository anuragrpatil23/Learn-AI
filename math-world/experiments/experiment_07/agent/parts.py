from lib import *
C=torch.load("data/wsp/m48_2.pt"); base={k:v.clone() for k,v in L.net.state_dict().items()}
for n,ks in [("layer 1 neuron only","blocks.1"),("layer 2 neurons only","blocks.2"),("both","blocks")]:
    L.net.load_state_dict({**base,**{k:v for k,v in C.items() if k.startswith(ks)}}); r=table(); print(f"{n} mean {sum(r.values())/len(r):.3f}",show(r),flush=True)
T=[("What is {}*{}?",lambda a,b:a*b),("What is ({}+{})?",lambda a,b:a+b),("Let x = {}+{}. What is x?",lambda a,b:a+b),("What is {}+{}*2?",lambda a,b:a+2*b),("What is {}+{}+5?",lambda a,b:a+b+5),("What is -{}+{}?",lambda a,b:b-a),("{}-{}",lambda a,b:a-b),("{}+{}",lambda a,b:a+b)]
pr=[(a,b) for a in range(2,10) for b in range(1,10)]
for m,sd in [("original",base),("edited",{**base,**C})]:
    L.net.load_state_dict(sd); print(m,[(tm,sum(x==str(f(a,b)) for x,(a,b) in zip(gen([tm.format(a,b) for a,b in pr],n=5),pr))) for tm,f in T],"of 72",flush=True)

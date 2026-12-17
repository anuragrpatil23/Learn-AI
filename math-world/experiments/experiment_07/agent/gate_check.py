"""After the hidden test: do the new neurons fire in longer, composed questions (written by hand) with no tight sum?"""
import sys, random, collections; sys.path[:0]=['interp','experiments/experiment_07/agent']
from ask import *
from corpus import corpus
T=["Let t(c) = {p}*c**2 + {a}*c - {b}. Let k(c) = -{r}*c**2 - {b}*c + {a}. Calculate {p}*k(c) + {r}*t(c).",
"Let u(x) = -x**3 + {p}*x - {r}. Let w(x) = {a}*x**3 - x**2 + {b}. Determine {r}*u(x) - {p}*w(x).",
"Suppose {p}*j - {a} = -{r}*j + {b}. Suppose 0 = -j*s + {r}*s + {a}. Let m = s + -{p}. Is m a multiple of {r}?",
"Let v = -{a} + {b}. Let z = v + {p}. Solve z*q + {r}*q = -{b} for q.",
"Three letters picked without replacement from {{q: {p}, e: {r}, t: 4}}. Give prob of sequence qet.",
"Calculate prob of picking 2 h and 1 z when three letters picked without replacement from hhzhzzhhkkzh.",
"Let o be (-{a})/(-{b}) - (-{p})/{r}. Let y be {p}/(-{r}) - -{a}. Which is the biggest value? (a) y (b) -{p} (c) o",
"Let b(n) be the third derivative of n**5/{a} - {p}*n**4/{r} + {b}*n**2. Factor b(g).",
"Express -{a}*x**2 + {b}*x + {p} - {r}*x**2 + (x - {p})*({r}*x + 1) as a*x**2 + b*x + c and give c."]
r=random.Random(21); long=[(i,t.format(a=r.randrange(2,99),b=r.randrange(2,99),p=r.randrange(2,10),r=r.randrange(2,10))) for i,t in enumerate(T) for _ in range(40)]
short=[(0,x) for x in corpus(392,55)]
C=torch.load("data/wsp/m48_2.pt"); base={k:v.clone() for k,v in L.net.state_dict().items()}
N={1:1734,2:1654}; L1=[1734,318,862,128,319]; L2=[1654,254,1809,1353,1233,752,1742,446,1614]
def tight(p,i): return p[i] in "+-" and i>0 and p[i-1].isdigit()
for name,Q in (("short",short),("long",long)):
    L.net.load_state_dict(base); B=gen([q for _,q in Q],n=10); L.net.load_state_dict({**base,**C}); A=gen([q for _,q in Q],n=10)
    print(name,"answers changed",sum(a!=b for a,b in zip(A,B)),"of",len(Q))
    for l,ns in ((1,L1),(2,L2)):
        places=0; qs=set(); by=collections.Counter(); top=0; ex=[]
        for k in range(0,len(Q),98):
            t=L.run_ids([L.encode(q) for _,q in Q[k:k+98]],keep=("mlp",)); m=t.mlp[l][:,:,ns].abs().max(-1).values.cpu()
            for j,n in enumerate(t.length):
                row=t.row(j); bad=any(tight(row,i) for i in range(n))
                if bad: continue
                for i in range(n):
                    top=max(top,float(m[j,i]))
                    if m[j,i]>.5:
                        places+=1; qs.add(k+j); by[row[i]]+=1
                        if len(ex)<4: ex.append(("".join(row[max(0,i-14):i+1]),round(float(m[j,i]),1)))
        print(f"  layer {l}: new neurons above 0.5 at {places} places in {len(qs)} questions with no tight sum, largest {top:.2f}",by.most_common(6),ex)
    if name=="long": print("  changed by template",collections.Counter(i for (i,_),a,b in zip(Q,A,B) if a!=b))

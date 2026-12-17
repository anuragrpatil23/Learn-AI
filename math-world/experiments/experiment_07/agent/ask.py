import sys; sys.path.insert(0,'interp')
from hooks import *
L=Lens()
def gen(qs,edit=None,n=8):
    R=[L.encode(q) for q in qs]; done=[None]*len(qs); out=[[] for _ in qs]
    for _ in range(n):
        t=L.run_ids(R,edit,keep=())
        for i in range(len(R)):
            if done[i]: continue
            k=int(t.logits[i,t.length[i]-1].argmax())
            if k==END: done[i]=1
            else: out[i].append(k); R[i]=R[i]+[k]
    return [L.decode(o) for o in out]
if __name__=="__main__":
    T=["What is {}+{}?","What is {} + {}?","{}+{}","Calculate {}+{}.","What is {}-{}?","What is {} - {}?","What is {}*{}?","What is {}+{}+5?","What is {} +{}?","What is {}+ {}?","What is ({}+{})?","Let x = {}+{}. What is x?","What is -{}+{}?","What is 0+{}+{}?","What is {}+{}*2?", "Work out {}+{}.","What is the sum {}+{}?"]
    for tm in T:
        f=lambda a,b: eval(tm.replace("What is the sum","").replace("What is","").replace("Calculate","").replace("Work out","").replace("Let x =","").split(". What")[0].split("is x")[0].strip(" ?.").format(a,b)) 
        pr=[(a,b) for a in range(2,10) for b in range(1,10)]
        g=gen([tm.format(a,b) for a,b in pr])
        ok=sum(x==str(f(a,b)) for x,(a,b) in zip(g,pr)); sec=sum(x==str(b) for x,(a,b) in zip(g,pr))
        print(f"{tm:30s} right {ok}/72  =b {sec}", list(zip(pr,g))[20:26])
    print(L.run("What is 4+3?").pieces)

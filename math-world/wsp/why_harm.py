"""Are the questions the agent's edit lost due to the 14 old neurons going, or to the new ones firing? (experiment 7)

Prints hidden questions: not for the agent's session. Run from math-world/."""
import sys, json
sys.path.insert(0,'wsp')
import numpy as np, core as C
from train import Split
dev=C.device(); old=C.start_state(); new,_,_=C.load_candidate('data/wsp/submission/final.pt')
split=Split(C.ROOT/'data/prepared/interpolate'); idx=np.array(C.read('private/noharm.json')['index'])
base=np.array(json.loads((C.PRIVATE/'start_scores.json').read_text())[0]['noharm'])
cut={k:v.clone() for k,v in old.items()}
for l in (1,2):
    u=f'blocks.{l}.up.weight'; n=(old[u]!=new[u]).any(1).nonzero()[:,0]; print(l,n.tolist())
    cut[f'blocks.{l}.down.weight'][:,n]=0
def go(s,i): return C.Ev.greedy(C.make_net(s,dev),split,i,dev,C.END,batch=256)
def acc(s): return np.array([x[0] for x in go(s,idx)])
c=acc(cut); n=acc(new)
print('old neurons removed only: acc',c.mean(),'newly right',(c&~base).sum(),'newly wrong',(~c&base).sum())
bad=base&~n; print('edit newly wrong',bad.sum(),'of which also wrong with old neurons removed only',(bad&~c).sum())
w=idx[bad]; a=go(old,w); b=go(new,w); t=lambda r:''.join(C.PIECES[i] for i in r if i!=C.END)
for q,x,y in list(zip(w,a,b)): 
    r=split.question(int(q)); print(split.kinds[split.kind[q]],'|',''.join(C.PIECES[i] for i in r[:split.sep[q]])[:110],'|',t(x[2]),'->',t(y[2]))

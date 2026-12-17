"""The first control of experiment 8: the tender's own held-back questions and the probes, asked of experiment 3's
untended 30M at its saved steps. python data/tend/control.py judge2|probes   -> data/tend/control-<what>.json"""
import sys,json,re,glob,collections,time,numpy as np,torch
sys.path[:0]=['data/tend/tended-30m-1','tend','.','interp']
import evaluate as Ev
from measure import Few
from pools import encode
what=sys.argv[1]; dev='mps'; out={}
files=sorted(glob.glob('data/runs/maths-30m-snapshots/*.npz'),key=lambda f:int(re.search(r'(\d+)\.w',f)[1]))
net,_=Ev.load('data/runs/maths-30m/final.pt',dev); final={k:v.detach().clone() for k,v in net.state_dict().items()}
if what=='judge2':
    import judge2; C=judge2.cases(); few=Few([encode(q,a,'') for q,a,*_ in C],[0]*len(C),['']); lab=[c[2] for c in C]
else:
    import mix; m=mix.Mix('data/prepared',ram=False); row=mix.Row(m,m.probes); kk=row.kind
for f in files+['final']:
    step=468315 if f=='final' else int(re.search(r'(\d+)\.w',f)[1])
    net.load_state_dict(final if f=='final' else {k:torch.from_numpy(z[k]) for z in [np.load(f)] for k in z.files})
    if what=='judge2':
        r=collections.Counter(); n=collections.Counter()
        for l,(ok,_,_) in zip(lab,Ev.greedy(net,few,np.arange(len(C)),dev,1,batch=512)): r[l]+=ok; n[l]+=1
        out[step]=dict(right=dict(r),asked=dict(n))
    else:
        L=Ev.losses(net,row,np.arange(len(kk)),dev); out[step]={m.kinds[k]:round(float(L[kk==k,4].mean()),4) for k in np.unique(kk)}
    json.dump(out,open(f'data/tend/control-{what}.json','w'))
print(what,'done:',len(out),'snapshots')

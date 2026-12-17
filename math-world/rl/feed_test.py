"""Does making the next problems slow the program that launches the GPU's work? No GPU needed (learn-ai experiment 4).

Times many tiny decoding passes (one row, so nearly all of it is the program's own work) alone, beside Feed's thread, and
beside Feed in its own process. For a Minerva job's 8 cores:
  ZONE_WORKERS=6 taskset -c 0-7 python rl/feed_test.py <1M or 30M final.pt>
"""
import functools
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import problems as Pr


def make(n):
    g=Pr.Generator(); K=g.m.TRAIN_KINDS; L=Pr.Levels(K,g.top,start=7,hold=True)
    return Pr.Feed(g,L,K,n,5,{d["question"] for x in("interpolate","extrapolate") for d in Pr.read_set(x)},shares={k:.1 for k in K[2:]})


if __name__ == "__main__":
    from evaluate import load
    torch.set_num_threads(1)
    net,_=load(sys.argv[1], "cpu"); g=Pr.Generator(); L=Pr.Levels(g.m.TRAIN_KINDS,g.top,start=7,hold=True)
    x=torch.randint(3,350,(1,60)); m=torch.ones(1,1,1,200,dtype=torch.bool)
    def passes(stop):
        t=[time.perf_counter()]
        with torch.no_grad():
            while not stop(time.perf_counter()-t[0]):
                c=[{} for _ in net.blocks]; net(x,cache=c)
                for i in range(20): net(x[:,:1],m[...,:61+i],cache=c,start=60+i)
                t.append(time.perf_counter())
        d=np.diff(t)/21*1e3; return "total passes %d, median %.3f mean %.3f ms a pass, longest stretch of 21: %.0f ms"%(21*len(d),np.median(d),d.mean(),d.max()*21)
    print("alone          ",passes(lambda s:s>3))
    for n in(1024,4096):
        f=make(n); f._make(0,dict(L.level))
        for s in(1,2):
            f.start(s); t=time.time(); print(n,"thread ",passes(lambda _:f.next.done()),"%.1f s"%(time.time()-t))
        a=Pr.Apart(functools.partial(make,n),L); a.get(0); a.line.poll(60); a.line.recv()
        for s in(2,3):
            a.start(s); t=time.time(); print(n,"process",passes(lambda _:a.line.poll()),"%.1f s"%(time.time()-t)); a.line.recv()
    print("alone again    ",passes(lambda s:s>3))

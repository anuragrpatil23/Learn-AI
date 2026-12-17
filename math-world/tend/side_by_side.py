import json,math
P={int(k):v for k,v in json.load(open('data/tend/control-judge2.json')).items()}; T={}
for x in open('data/tend/tended-30m-1/fresh/results.jsonl'):
    r=json.loads(x)
    if any('joins: ' in k for k in r['asked']): T[r['step']]=r
ALL=('remainder','rounding','multiple','comparing','solving'); HELD=('remainder','multiple','comparing')
g=lambda r,t,ks:sum(r['right'].get(f'joins: {k}, {t}',0) for k in ks); n=lambda ks:sum(53 if k=='rounding' else 60 for k in ks)
def between(s,t,ks):
    lo=max(x for x in P if x<=s); hi=min(x for x in P if x>=s); a,b=g(P[lo],t,ks),g(P[hi],t,ks)
    return a if lo==hi else a+(b-a)*(s-lo)/(hi-lo)
print('plain run, joined five kinds of 293:',{s:g(P[s],'joined',ALL) for s in sorted(P)}); print('plain run, plain numbers:',{s:g(P[s],'plain',ALL) for s in sorted(P)})
print('plain run, function joined of 60:',{s:P[s]['right'].get('joins: function, joined',0) for s in sorted(P)})
for ks,name in ((ALL,f'five kinds, of {n(ALL)}'),(HELD,f'remainder, multiple and comparing, held back to step 330,000, of {n(HELD)}')):
    print('\n'+name); print('step | tended joined | untended nearest (step) | untended between | tended plain | untended plain nearest')
    for s in sorted(T):
        c=min(P,key=lambda x:abs(x-s)); print(f"{s:7,} | {g(T[s],'joined',ks):3d} | {g(P[c],'joined',ks):3d} ({c:,}) | {between(s,'joined',ks):5.0f} | {g(T[s],'plain',ks)} | {g(P[c],'plain',ks)}")
print('\nuntended, finished, by kind joined/plain:',{k:(P[468315]['right'].get(f'joins: {k}, joined',0),P[468315]['right'].get(f'joins: {k}, plain',0)) for k in ALL+('function',)})

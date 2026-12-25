from model import *
m=load();x,y,c,t=diag();y=np.asarray(y)
n=len(FEATURES);src,dst=EDGES
deg=torch.bincount(dst,minlength=n).float()
def run(mode,sc=(1,1,1),own=(1,1,1)):
    h=FEATURES
    for i,(o,nb) in enumerate(zip(m.own,m.nb)):
        if mode=='sum': w=torch.ones(len(src))
        elif mode=='mean': w=1/deg[dst]
        elif mode=='gcn': w=1/(deg[dst]*deg[src]).sqrt()
        a=torch.zeros_like(h).index_add_(0,dst,h[src]*w[:,None])
        h=(o.weight@h.T).T*own[i]+o.bias+nb(a)*sc[i]
        if i<2:h=F.relu(h)
    p=h[x].argmax(1).numpy();return p
with torch.no_grad():
    d=deg[x].numpy()
    for mode in ('sum','mean','gcn'):
        for s in (0,.25,.5,1,2,4):
            p=run(mode,(s,s,s));ok=p==y
            print(mode,s,ok.mean().round(3),[ok[(d>=a)&(d<b)].mean().round(2) for a,b in ((0,2),(2,4),(4,8),(8,999))],np.bincount(p,minlength=3))
    print(np.bincount(y),[((d>=a)&(d<b)).sum() for a,b in ((0,2),(2,4),(4,8),(8,999))])
    print(EDGES[:,:5], "selfloops",(src==dst).sum().item(),"dups",len(src)-len(torch.unique(src*n+dst)))

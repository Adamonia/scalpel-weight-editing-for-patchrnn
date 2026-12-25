from a2 import *
print("=======")
e=EDGES;print("edge-weighted mean degree",(deg**2).sum().item()/deg.sum().item(),"mean",deg.mean().item(),"diag mean",deg[x].mean().item())
lab=dict(zip(x.tolist(),y.tolist()));P0=run(m,(0,0,0))[0].argmax(1)
print("neighbour same class (own-only preds)",(P0[e[0]]==P0[e[1]]).float().mean().item())
for i in range(3):
    for n in("own","nb"):
        w=getattr(m,n)[i].weight;b=1/w.shape[1]**.5;print(n,i,"init std %.4f actual %.4f inside init range %.3f"%(b/3**.5,w.std(),(w.abs()<=b).float().mean()))
import copy
def show(tag,L):
    p=L.argmax(1).numpy();ok=p[x]==y;d=deg[x].numpy()
    print(tag,met(L[x]),"low/mid/high deg acc",[round(ok[(d>=a)&(d<b)].mean(),2) for a,b in((1,2),(2,5),(5,999))])
for s in [0,.02,.05,.08,.1,.12,.15,.2,.25,.3]: show("scale all %s"%s,run(m,(s,)*3)[0])
def lr(W,r):
    U,S,V=torch.linalg.svd(W,full_matrices=False);return (U[:,:r]*S[:r])@V[:r]
for r in (3,5,8):
  for s in (.1,.2,.4):
    q=copy.deepcopy(m)
    for i in (0,1): q.nb[i].weight.copy_(lr(q.nb[i].weight,r))
    show("lowrank %d x%s"%(r,s),run(q,(s,)*3)[0])
for a in (.05,.1,.2,.3,.5,1):
    q=copy.deepcopy(m)
    for i in range(3): q.nb[i].weight.copy_(q.own[i].weight)
    show("nb=own*%s"%a,run(q,(a,)*3)[0])
    show("  only layer2 nb=own*%s, others .1"%a,run(type(m)(L=3) if 0 else (lambda z:(z.nb[2].weight.copy_(z.own[2].weight),z)[1])(copy.deepcopy(m)),(.1,.1,a))[0])

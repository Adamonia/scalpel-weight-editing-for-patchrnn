from model import *
m=load();x,y,c,t=diag();y=torch.as_tensor(np.asarray(y));x=np.asarray(x)
deg=torch.bincount(EDGES[1],minlength=len(FEATURES)).float()
def run(mask0=None,mask1=None,ret=False):
    h=FEATURES;acts=[]
    for i,(o,n) in enumerate(zip(m.own,m.nb)):
        z=o(h)+n(torch.zeros_like(h).index_add_(0,EDGES[1],h[EDGES[0]]))
        if i<2:
            h=F.relu(z);mk=(mask0,mask1)[i]
            if mk is not None: h=h*mk
            acts.append(h)
        else: h=z
    return (h,acts) if ret else h
def ev(L): L=L[x];return (L.argmax(1)==y).float().mean().item(),F.cross_entropy(L,y).item()
with torch.no_grad():
    L,A=run(ret=True);print("base",ev(L))
    Lx=L[x];print("T-fit",[ (T,round(F.cross_entropy(Lx/T,y).item(),3)) for T in (1,2,4,8,16)])
    pred=L[x].argmax(1);d=deg[x]
    for lo,hi in ((0,2),(2,4),(4,8),(8,20),(20,1000)):
        s=(d>=lo)&(d<hi);print("deg",lo,hi,int(s.sum()),(pred[s]==y[s]).float().mean().item())
    for layer in (0,1):
        o,n=m.own[layer],m.nb[layer];nxo,nxn=m.own[layer+1],m.nb[layer+1]
        res=[]
        for u in range(64):
            mk=torch.ones(64);mk[u]=0;a,l=ev(run(**{f"mask{layer}":mk}));res.append((a,l,u))
        base=ev(L)
        print("layer",layer,"units: best ablations")
        for a,l,u in sorted(res,key=lambda r:r[1])[:5]+sorted(res,key=lambda r:r[1])[-5:]:
            h=A[layer][:,u]
            print(u,"acc %.3f loss %.3f"%(a,l),"frac %.2f mean %.3f max %.1f"%((h>0).float().mean(),h.mean(),h.max()),
             "in own %.2f nb %.2f bias %.3f"%(o.weight[u].norm(),n.weight[u].norm(),o.bias[u]),"in mean %.4f %.4f"%(o.weight[u].mean(),n.weight[u].mean()),
             "out own %.2f nb %.2f"%(nxo.weight[:,u].norm(),nxn.weight[:,u].norm()),
             "outvals",(nxn.weight[:,u].numpy().round(2).tolist() if layer==1 else ""))

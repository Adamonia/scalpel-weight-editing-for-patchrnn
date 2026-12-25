from model import *
m=load();x,y,cn,t=diag()
X=torch.from_numpy(np.asarray(x));Y=torch.from_numpy(np.asarray(y)).long()
print(X.shape,X.mean(),X.std(),X.min(),X.max(),cn)
with torch.no_grad():
    h=X.flatten(1)
    for i,l in enumerate(m.l):
        z=l(h);W=l.weight;sv=torch.linalg.svdvals(W)
        rn=W.norm(dim=1);cnm=W.norm(dim=0);b=l.bias
        a=F.relu(z) if i<len(m.l)-1 else z
        print(i,"W",tuple(W.shape),"mean %.4g std %.4g max %.3g"%(W.mean(),W.std(),W.abs().max()),"sv",[round(float(v),2) for v in sv[:6]])
        print("  rownorm q",[round(float(v),3) for v in torch.quantile(rn,torch.tensor([0,.01,.5,.99,1.]))],"colnorm q",[round(float(v),3) for v in torch.quantile(cnm,torch.tensor([0,.01,.5,.99,1.]))])
        print("  bias q",[round(float(v),3) for v in torch.quantile(b,torch.tensor([0,.01,.5,.99,1.]))])
        print("  preact mean %.3f std %.3f"%(z.mean(),z.std()),"dead",int((a.max(0).values<=0).sum()),"always",int(((z>0).all(0)).sum()),"frac>0 %.3f"%((z>0).float().mean()))
        h=a
    print("acc",(h.argmax(1)==Y).float().mean(),"loss",F.cross_entropy(h,Y))
    print(torch.bincount(h.argmax(1)),torch.bincount(Y))

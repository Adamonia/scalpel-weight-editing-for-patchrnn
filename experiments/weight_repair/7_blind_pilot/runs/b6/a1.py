from model import *
np.set_printoptions(precision=3,suppress=True,linewidth=180)
m=load();x,y,c,_=diag();x=np.asarray(x);y=np.asarray(y)
print(x.shape,x.mean(),x.std(),np.bincount(y),c)
with torch.no_grad():
    lo=forward(m,x);p=lo.argmax(1).numpy();print("acc",(p==y).mean())
    cm=np.zeros((10,10),int);np.add.at(cm,(y,p),1);print(cm)
    print("logit mean",lo.mean(0).numpy(),"std",lo.std(0).numpy())
    h=torch.from_numpy(x).flatten(1).float()
    for i,l in enumerate(m.l):
        W=l.weight;b=l.bias;s=torch.linalg.svdvals(W)
        rn=W.norm(dim=1);cn=W.norm(dim=0)
        z=l(h);a=F.relu(z)
        print(i,tuple(W.shape),"W mean %.4f std %.4f max %.3f kurt %.2f"%(W.mean(),W.std(),W.abs().max(),((W-W.mean())**4).mean()/W.var()**2),"sv",s[:6].numpy(),"min",s[-3:].numpy(),"nsmall",int((s<1e-3*s[0]).sum()))
        for n,v in(("row",rn),("col",cn),("bias",b)):
            q=v.sort().values;print("  ",n,"mean %.3f std %.3f"%(v.mean(),v.std()),"lo",q[:4].numpy(),"hi",q[-4:].numpy(),v.argsort()[-4:].tolist(),"lo",v.argsort()[:4].tolist())
        am=a.mean(0);print("   act mean %.3f max unit %s dead %d alwayson %d nz %.3f"%(am.mean(),am.sort().values[-4:].numpy(),(a.max(0)[0]==0).sum(),((z>0).all(0)).sum(),(z>0).float().mean()), "effrank %.1f"%((lambda q:(q.sum()**2/(q**2).sum()))(torch.linalg.svdvals(a-am)**2)), "uniq vals",W.unique().numel(), "zeros",int((W==0).sum()))
        h=a
    W=m.l[-1].weight;print("out rows",W.norm(dim=1).numpy(),"bias",m.l[-1].bias.numpy())

from model import *
m=load();x,y,c,t=diag();x=np.asarray(x);y=np.asarray(y)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print(x.shape,x.dtype,x.mean(),x.std(),x.min(),x.max(),np.bincount(y),c)
with torch.no_grad():
    lo=forward(m,x).numpy();p=lo.argmax(1);print("acc",(p==y).mean());cm=np.zeros((10,10),int);np.add.at(cm,(y,p),1);print(cm);print("mean logits",lo.mean(0),lo.std(0))
    h=torch.tensor(x).flatten(1)
    for i,l in enumerate(m.l):
        W=l.weight;b=l.bias;s=torch.linalg.svdvals(W);r=W.norm(dim=1);cn=W.norm(dim=0)
        q=lambda v:np.quantile(v.numpy(),[0,.01,.25,.5,.75,.99,1])
        print(f"\nL{i} {tuple(W.shape)} std {W.std():.4f} mean {W.mean():.5f} absmax {W.abs().max():.3f} zeros {(W==0).sum()} kurt {(((W-W.mean())/W.std())**4).mean():.2f} uniq {len(W.unique())}")
        print(" sv",s[:8].numpy(),s[-3:].numpy(),"stable rank",float((s**2).sum()/s[0]**2));print(" row",q(r));print(" col",q(cn));print(" bias",q(b),float(b.mean()))
        z=l(h);a=F.relu(z) if i<len(m.l)-1 else z
        nn_=F.normalize(W,dim=1);g=nn_@nn_.T-torch.eye(len(W));print(" maxcos rows",float(g.max()),float(g.min()))
        print(" act mean %.3f std %.3f z std %.3f dead %d alwayson %d active %.3f"%(a.mean(),a.std(),z.std(),(a.max(0)[0]<=0).sum(),(z.min(0)[0]>0).sum(),(z>0).float().mean()))
        # class separability: leave-one-out nearest centroid, cosine
        f=F.normalize(a-a.mean(0),dim=1);Y=torch.tensor(y);S=f@f.T;S.fill_diagonal_(-9);print(" 1NN acc",float((Y[S.argmax(1)]==Y).float().mean()))
        h=a

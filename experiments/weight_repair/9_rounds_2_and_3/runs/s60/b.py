from model import *
m=load();x,y,cn,t=diag()
X=torch.from_numpy(np.asarray(x)).flatten(1);Y=torch.from_numpy(np.asarray(y)).long()
with torch.no_grad():
    W=m.l[-1].weight;print("head rownorm",W.norm(dim=1),W.mean(1),m.l[-1].bias)
    z=m(X);p=z.argmax(1)
    C=torch.zeros(10,10,dtype=int)
    for a,b in zip(Y,p):C[a,b]+=1
    print(C)
    H=[X];h=X
    for l in m.l[:-1]: h=F.relu(l(h));H.append(h)
    for i,h in enumerate(H):
        # leave-one-out-free separability diagnostics
        mu=torch.stack([h[Y==c].mean(0) for c in range(10)])
        n=torch.tensor([(Y==c).sum() for c in range(10)])
        g=h.mean(0);B=(n[:,None]*(mu-g)**2).sum();Wi=((h-mu[Y])**2).sum()
        # split-half nearest centroid
        a=torch.arange(300)%2==0
        mu2=torch.stack([h[a&(Y==c)].mean(0) for c in range(10)])
        acc=(torch.cdist(h[~a],mu2).argmin(1)==Y[~a]).float().mean()
        s=torch.linalg.svdvals(h-g)
        print(i,"fisher %.3f ncc %.3f meanact %.3f norm %.2f top sv share %.3f"%(B/Wi,acc,h.mean(),h.norm(dim=1).mean(),(s[0]**2/(s**2).sum())))
    # input stats
    Xr=X.reshape(-1,32,33)
    print("freqmean",Xr.mean((0,2)));print("timemean",Xr.mean((0,1)))
    for i,l in enumerate(m.l):
        W=l.weight
        r=W.norm(dim=1);mr=W.mean(1)/W.std(1)*W.shape[1]**.5
        print(i,"rowmean z q",torch.quantile(mr,torch.tensor([0,.01,.1,.5,.9,.99,1.])).numpy().round(1),"b-rmean corr",float(torch.corrcoef(torch.stack([mr,l.bias]))[0,1]))

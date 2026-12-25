from model import *
x,y,c,t=diag();m=load();y=torch.from_numpy(np.asarray(y))
with torch.no_grad():
    h=torch.from_numpy(x).flatten(1)
    for i,l in enumerate(m.l):
        w=l.weight;z=(w-w.mean())/w.std()
        print(i,"kurt %.2f zero %.3f pos %.3f"%((z**4).mean(),(w==0).float().mean(),(w>0).float().mean()),"rowmean z",round(float((w.mean(1)/(w.std(1)/w.shape[1]**.5)).abs().max()),1),"colmean z",round(float((w.mean(0)/(w.std(0)/w.shape[0]**.5)).abs().max()),1))
        h=l(h)
        if i<8:h=F.relu(h)
        # leave-one-out style centroid accuracy
        a,b=h[::2],y[::2];C=torch.stack([a[b==k].mean(0) for k in range(10)])
        q=torch.cdist(h[1::2],C).argmin(1)
        r=[round(float((q[y[1::2]==k]==k).float().mean()),2) for k in range(10)]
        print("  centroid",round(float((q==y[1::2]).float().mean()),3),r)
    o=h
    for k in (4,7,2):
        print(k,np.bincount(o[y==k].argmax(1).numpy(),minlength=10),"meanlogit",[round(float(v),1) for v in o[y==k].mean(0)])

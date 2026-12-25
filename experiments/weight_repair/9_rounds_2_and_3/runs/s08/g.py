from model import *
m=load();x,y,names,t=diag();x=torch.from_numpy(np.asarray(x,np.float32));y=torch.tensor(np.asarray(y))
with torch.no_grad():
    h=x.flatten(1)
    for i,l in enumerate(m.l):
        hc=h-h.mean(0);S=torch.linalg.svdvals(hc)
        r=(hc@l.weight.T).pow(2).mean(0).sqrt()/l.weight.norm(dim=1)/(hc.pow(2).sum(1).mean()/hc.shape[1])**.5
        print(i,"gain q",np.round(np.quantile(r.numpy(),[0,.05,.5,.95,1]),2),end=" ")
        h=F.relu(l(h)) if i<8 else l(h)
        if i<8:
            mu=torch.stack([h[y==c].mean(0) for c in range(10)]);d=mu-mu.mean(0);n=d.norm(dim=1);dn=d/n[:,None]
            print("sep",np.round((n/n.mean()).numpy(),2),"c68 %.2f"%(dn[6]@dn[8]))
        else: print(r)

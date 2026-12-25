from model import *
m=load();x,y,names,t=diag();x=torch.from_numpy(np.asarray(x,np.float32));y=torch.tensor(np.asarray(y))
with torch.no_grad():
    h=x.flatten(1);A=[h]
    for l in m.l[:-1]: h=F.relu(l(h));A.append(h)
    a=A[8];W=m.l[8].weight;b=m.l[8].bias
    mu=torch.stack([a[y==c].mean(0) for c in range(10)]);d=mu-mu.mean(0)
    print("corr W row vs selectivity",[round(float(np.corrcoef(W[c],d[c])[0,1]),2) for c in range(10)])
    C=np.corrcoef(np.r_[W.numpy(),d.numpy()])[:10,10:];print(np.round(C,2))
    print("centroid norms",d.norm(dim=1))
    o=m(x)
    # logit offsets needed per class (diagnostic only)
    for c in range(10):
        best=max((((o+torch.eye(10)[c]*v).argmax(1)==y).float().mean().item(),v) for v in np.arange(-6,6.1,.25));print(c,"offset",best,end="; ")
    print()
    for c in range(10):
        best=max((((o*(1+torch.eye(10)[c]*(v-1))).argmax(1)==y).float().mean().item(),v) for v in [-1,0,.5,.8,1.2,1.5,2,3,4]);print(c,"scale",best,end="; ")

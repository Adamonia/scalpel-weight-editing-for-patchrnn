from model import *
m=load();x,y,c,t=diag();y=np.asarray(y);print(c)
W=m.l[-1].weight.detach();b=m.l[-1].bias.detach()
print("rown",W.norm(dim=1).numpy().round(3),"\nmean",W.mean(1).numpy().round(5),"\nb",b.numpy().round(3))
with torch.no_grad():
    h=torch.from_numpy(x).flatten(1)
    for i,l in enumerate(m.l):
        h=l(h) if i==len(m.l)-1 else F.relu(l(h))
        a=h.numpy()
        # leave-one-out nearest centroid (diagnostic only)
        C=np.stack([a[y==k].sum(0) for k in range(10)]);n=np.bincount(y)
        ok=0;per=np.zeros(10)
        for j in range(len(y)):
            Cj=C.copy();nn_=n.copy();Cj[y[j]]-=a[j];nn_[y[j]]-=1
            q=((Cj/nn_[:,None]-a[j])**2).sum(1).argmin()==y[j];per[y[j]]+=q
        print(i,per.sum()/300,(per/n).round(2))
    o=h.numpy()
    print("mean logit by true class"); print(np.stack([o[y==k].mean(0) for k in range(10)]).round(1))
    cov=(W@W.T).numpy();d=np.sqrt(np.diag(cov));print((cov/np.outer(d,d)).round(2))

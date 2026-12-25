from model import *
m=load();x,y,c,t=diag();y=np.asarray(y)
W=m.l[0].weight.detach().numpy().reshape(512,32,33)
W=W-W.mean((1,2),keepdims=True)
s=((W[:,1:]*W[:,:-1]).mean((1,2))+(W[:,:,1:]*W[:,:,:-1]).mean((1,2)))/2/(W**2).mean((1,2))
print("smooth hist",np.histogram(s,10))
def ncm(a):
    C=np.stack([a[y==k].sum(0) for k in range(10)]);n=np.bincount(y);r=0
    for j in range(300):
        Cj=C.copy();q=n.copy();Cj[y[j]]-=a[j];q[y[j]]-=1
        r+=((Cj/q[:,None]-a[j])**2).sum(1).argmin()==y[j]
    return r/300
print("input ncm",ncm(x.reshape(300,-1)))
with torch.no_grad():
    h=torch.from_numpy(x).flatten(1)
    for l in m.l[:-1]: h=F.relu(l(h))
h=h.numpy();mu=np.stack([h[y==k].mean(0) for k in range(10)]);mu-=mu.mean(0)
H=m.l[8].weight.detach().numpy();H=H-H.mean(0)
M=H@mu.T/np.linalg.norm(H,axis=1)[:,None]/np.linalg.norm(mu,axis=1)[None]
print("cos head row vs class mean\n",M.round(2))

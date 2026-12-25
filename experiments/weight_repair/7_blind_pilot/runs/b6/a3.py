from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=load();x,y,c,_=diag();x=np.asarray(x);y=np.asarray(y);N=np.bincount(y)
with torch.no_grad():
    hs=[];h=torch.from_numpy(x).flatten(1).float()
    for l in m.l[:-1]: h=F.relu(l(h));hs.append(h.numpy().astype('f8'))
    lo=m.l[-1](h).numpy().astype('f8')
P=np.exp(lo-lo.max(1,keepdims=True));P/=P.sum(1,keepdims=True)
print("n pred",np.bincount(lo.argmax(1),minlength=10),"sum p",P.sum(0),"true",N)
t=lo[np.arange(300),y];o=lo.copy();o[np.arange(300),y]=-99;mg=t-o.max(1)
print("class: median true logit / median margin / q10 margin / nll")
for k in range(10): q=y==k;print(k,np.round([np.median(t[q]),np.median(mg[q]),np.quantile(mg[q],.1),-np.log(P[q,k]).mean()],2))
print("logit class means");print(np.stack([lo[y==k].mean(0) for k in range(10)]))
for k in range(10):
    print("bias",k,[(b,round(((lo+b*np.eye(10)[k]).argmax(1)==y).mean(),3)) for b in(-2,-1,-.5,.5,1,2,3,4)])
print("scale7",[(g,round(((lo*np.where(np.arange(10)==7,g,1)).argmax(1)==y).mean(),3)) for g in(1.1,1.2,1.5,2)])
u,s,v=np.linalg.svd(lo-lo.mean(0),full_matrices=False);print("logit sv",s)
for r in range(1,9):
    G=[]
    for g in(0,.5,1.5,2,3):
        w=np.where(np.arange(10)>=r,g,1);G.append(round((((u*s*w)@v+lo.mean(0)).argmax(1)==y).mean(),3))
    print("PC>=",r,"gain 0,.5,1.5,2,3:",G)
# diagnostic only: how much class information each layer holds (5-fold ridge readout, never used as edit)
rng=np.random.default_rng(0);f=rng.permutation(300)%5;Y=np.eye(10)[y]
for n,H in [("x",x.reshape(300,-1).astype('f8'))]+[(i,H) for i,H in enumerate(hs)]:
    r=[]
    for lam in(.01,.1,1):
        ok=0
        for k in range(5):
            a=f!=k;mu=H[a].mean(0);A=H[a]-mu;K=A@A.T;q=lam*np.trace(K)/len(K)
            pr=(H[~a]-mu)@A.T@np.linalg.solve(K+q*np.eye(len(K)),Y[a]-Y[a].mean(0));ok+=(pr.argmax(1)==y[~a]).sum()
        r.append(round(ok/300,3))
    print("info",n,r)

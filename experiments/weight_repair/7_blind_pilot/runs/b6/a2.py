from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=230)
m=load();x,y,c,_=diag();x=np.asarray(x);y=np.asarray(y)
def acc(z):
    with torch.no_grad(): return (forward(m,z.astype('float32')).argmax(1).numpy()==y).mean()
W=m.l[0].weight.detach()
print("colnorm map/ (rows=dim32)");print(W.norm(dim=0).reshape(32,33).numpy()[:, ::2])
print("x mean map");print(x.mean(0)[:, ::2]);print("x std map");print(x.std(0)[:, ::2])
print("x range",x.min(),x.max(),"per-sample mean std",x.mean((1,2)).std(),x.std((1,2)).mean())
Z=x.reshape(300,-1)
with torch.no_grad():
    h=torch.from_numpy(x).flatten(1).float()
    def ncm(h):
        h=h.numpy().astype('f8');n=0;pc=np.zeros(10)
        S=np.stack([h[y==k].sum(0) for k in range(10)]);N=np.bincount(y)
        for i in range(300):
            C=S.copy();M=N.copy();C[y[i]]-=h[i];M[y[i]]-=1;C=C/M[:,None]
            ok=((h[i]-C)**2).sum(1).argmin()==y[i];n+=ok;pc[y[i]]+=ok
        return round(n/300,3),(pc/N)
    print("input",*ncm(h))
    for i,l in enumerate(m.l[:-1]):
        z=l(h);W=l.weight
        r=F.normalize(W,dim=1);G=r@r.T-torch.eye(len(r));cc=F.normalize(W,dim=0);H=cc.T@cc-torch.eye(cc.shape[1])
        h=F.relu(z);s=torch.linalg.svdvals(h-h.mean(0));print(i,"loo-ncm",*ncm(h),"maxcos row %.2f %.2f col %.2f %.2f"%(G.max(),G.min(),H.max(),H.min()),"meanpart %.2f"%(h.mean(0).norm()**2*300/h.norm()**2),"sv",(s[:10]/s[0]).numpy())
    lo=m.l[-1](h);p=lo.softmax(1);e=(lo.argmax(1).numpy()!=y)
    print("conf",p.max(1)[0].mean(),"nll",F.cross_entropy(lo,torch.tensor(y)),"err conf",p.max(1)[0][torch.tensor(e)].numpy())
    for i in np.where(e)[0]:
        print(i,y[i],lo[i].numpy())
print("time/freq shifts",[(k,round(acc(np.roll(x,k,2)),3),round(acc(np.roll(x,k,1)),3)) for k in(-3,-2,-1,1,2,3)])
print("scale",[(k,round(acc(x*k),3)) for k in(.25,.5,.7,1.5,2)],"offset",[(k,round(acc(x+k),3)) for k in(-1,-.5,-.2,.2,.5,1)])
rng=np.random.default_rng(0);print("noise",[(k,round(acc(x+k*rng.normal(size=x.shape)),3)) for k in(.1,.3,.6,1)])

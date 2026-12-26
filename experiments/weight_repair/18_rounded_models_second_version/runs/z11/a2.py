import torch,model as M,numpy as np,time
t0=time.time();m=M.load();x,y,c,_=M.diag();y=np.array(y);N=300
acc={};feat=[]
def hk(n):
    def f(mod,i,o):
        v=i[0];a=acc.setdefault(n,[0,0,0]);a[0]=a[0]+v.mean((2,3)).sum(0);a[1]=a[1]+(v**2).mean((2,3)).sum(0);a[2]+=len(v)
    return f
for n,p in m.named_modules():
    if isinstance(p,torch.nn.BatchNorm2d): p.register_forward_hook(hk(n))
m.classifier.register_forward_hook(lambda mod,i,o:feat.append(i[0]))
with torch.no_grad(): o=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,N,50)])
torch.save((o,torch.cat(feat),acc),"act.pt")
print("BN: median/max |dmu|/sd , var ratio q01 med q99, outliers")
for n,p in m.named_modules():
    if n in acc:
        a=acc[n];mu=a[0]/a[2];v=a[1]/a[2]-mu**2;ok=p.running_var>1e-6
        d=((mu-p.running_mean)/p.running_var.clamp(min=1e-6).sqrt());r=v/p.running_var.clamp(min=1e-6)
        dd=d.abs()*ok;lr=(r.clamp(min=1e-6).log().abs()*ok);k=dd.argsort(descending=True)[:4];k2=lr.argsort(descending=True)[:4]
        q=r[ok].quantile(torch.tensor([.01,.5,.99]))
        print("%-16s live%d dmu %.3f max %s | r %.2f %.2f %.2f ext %s | deadvar max %.2g"%(n,ok.sum(),dd[ok].median(),[(int(i),round(float(d[i]),2)) for i in k],*q,[(int(i),round(float(r[i]),2)) for i in k2],v[~ok].max() if (~ok).any() else 0))
W=m.classifier.weight.data;b=m.classifier.bias.data;p=o.argmax(1).numpy()
nr=W.norm(dim=1);print("row norm",nr.min(),nr.median(),nr.max(),nr.argsort()[:5].tolist(),nr.argsort()[-5:].tolist());print("row mean",W.mean(1).min(),W.mean(1).max(),W.mean(1).abs().argsort()[-5:].tolist())
C=torch.nn.functional.normalize(W-W.mean(0),dim=1);C=C@C.T-torch.eye(100);v,i=C.flatten().sort(descending=True);print("cos",[(int(j)//100,int(j)%100,round(float(u),2)) for u,j in zip(v[:12:2],i[:12:2])])
print("bias z",[(int(i),round(float(b[i]),2)) for i in b.abs().argsort(descending=True)[:8]])
print("mean logit z",[(int(i),round(float(o.mean(0)[i]),2)) for i in o.mean(0).argsort(descending=True)[:6]],o.mean(0).std())
S=torch.linalg.svdvals(W);print("sv",S[:8],S[-4:])
n=np.bincount(y,minlength=100);pc=np.bincount(p,minlength=100);print("true n",np.unique(n,return_counts=True))
rec=np.bincount(y[p==y],minlength=100)
print("overpred",[(k,pc[k],n[k]) for k in np.argsort(n-pc)[:8]],"recall0",[(k,pc[k]) for k in range(100) if n[k] and rec[k]==0])
print("errs",[(int(a),int(q)) for a,q in zip(y,p) if a!=q]);print(time.time()-t0)

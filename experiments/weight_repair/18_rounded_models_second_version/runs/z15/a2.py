import torch,numpy as np,model as M
m=M.load();x,y,c,_=M.diag();y=np.asarray(y);f=[]
m.classifier.register_forward_hook(lambda k,i,o:f.append(i[0]))
with torch.no_grad(): L=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)])
f=torch.cat(f);np.save("feat.npy",f.numpy());np.save("logits.npy",L.numpy())
W=m.classifier.weight.detach();b=m.classifier.bias.detach();p=L.argmax(1).numpy()
print("acc",(p==y).mean(),"top5",np.mean([y[i] in L[i].topk(5).indices for i in range(300)]))
n=W.norm(dim=1);ml=L.mean(0);C=(W@W.T/n[:,None]/n);C.fill_diagonal_(-1)
z=lambda v:((v-v.median())/(1.4826*(v-v.median()).abs().median()))
for nm,v in (("norm",n),("bias",b),("meanlogit",ml),("wmean",W.mean(1)),("maxcos",C.amax(1))):
    q=z(v);t=q.abs().topk(6).indices;print(nm,[(int(i),c[i],round(float(v[i]),3),round(float(q[i]),1)) for i in t])
print("corr mean logit/bias",np.corrcoef(b,ml)[0,1],"n/ml",np.corrcoef(n,ml)[0,1])
for i in np.where(np.bincount(p,minlength=100)>=5)[0]: print("over",i,c[i],[c[j] for j in y[(p==i)&(y!=i)]])
r=np.array([(p[y==k]==k).mean() for k in range(100)])
for k in np.where(r<.4)[0]: print("low",k,c[k],round(r[k],2),"->",[c[j] for j in p[y==k]],"bias %.2f norm %.2f ml %.2f"%(b[k],n[k],ml[k]))
# class-mean feature vs weight alignment
mu=torch.stack([f[y==k].mean(0) for k in range(100)]);mu=mu-mu.mean(0);S=torch.nn.functional.normalize(mu,dim=1)@torch.nn.functional.normalize(W-W.mean(0),dim=1).T
d=S.diag();print("align med",d.median(),"low",[(int(i),c[i],round(float(d[i]),2),"best",c[int(S[i].argmax())]) for i in d.topk(8,largest=False).indices])
wc=W.norm(dim=0);fm=f.mean(0);print("feature col norm z",z(wc).abs().topk(5),"feat mean z",z(fm).abs().topk(5))
print("dead channels: count, |gain|/bias when conv filter is all-zero; zero downstream columns")
P=dict(m.named_modules())
for a,k in m.named_modules():
    if isinstance(k,(M.Block,M.First)):
        s=a
        for cv,bn in (("conv_pw","bn1"),("conv_dw","bn2"),("conv_pwl","bn3")) if isinstance(k,M.Block) else (("conv_dw","bn1"),("conv_pw","bn2")):
            w=getattr(k,cv).weight.detach();B=getattr(k,bn);e=w.flatten(1).abs().amax(1)
            zf=e==0;rv=B.running_var<1e-10
            s+=f" | {cv} zero {int(zf.sum())} rv0 {int(rv.sum())} mism {torch.where(zf!=rv)[0].tolist()[:6]}"
            if w.shape[1]>1: s+=f" zcol {int((w.abs().amax((0,2,3))==0).sum())}"
        print(s)

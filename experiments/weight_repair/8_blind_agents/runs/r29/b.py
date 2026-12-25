from model import *
m=load();x,y,c,_=diag();y=np.asarray(y);yt=torch.tensor(y)
with torch.no_grad():
    f=m.body(torch.from_numpy(x).float().unsqueeze(1)/255-.3).mean((2,3));L=m.fc(f)
W=m.fc.weight.detach()
P=np.zeros((10,10),int)
for a,b in zip(y,L.argmax(1).numpy()):P[a,b]+=1
print(P)
M=torch.stack([f[yt==k].mean(0) for k in range(10)])
print("mean logit by true class(rows)\n",np.round(torch.stack([L[yt==k].mean(0) for k in range(10)]).numpy(),1))
D=M-M.mean(0);Wc=W-W.mean(0)
cos=lambda a,b:(a@b.T)/(a.norm(dim=1)[:,None]*b.norm(dim=1)[None])
print("cos fc row vs class mean dir\n",np.round(cos(Wc,D).numpy(),2))
print("fc cos\n",np.round(cos(W,W).numpy(),2))
print("feat mean",np.round(f.mean(0).numpy(),2).tolist());print("std",np.round(f.std(0).numpy(),2).tolist())
# separability of features: LOO nearest-mean
s=f.std(0)+1e-3;g=f/s
pred=[]
for i in range(len(y)):
    mm=torch.stack([g[(yt==k)&(torch.arange(len(y))!=i)].mean(0) for k in range(10)]);pred.append(((mm-g[i])**2).sum(1).argmin().item())
pred=np.array(pred);print("ncm acc",(pred==y).mean(),[round((pred[y==k]==k).mean(),2) for k in range(10)])

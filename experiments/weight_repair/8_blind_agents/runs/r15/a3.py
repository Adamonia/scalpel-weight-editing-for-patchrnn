import torch,numpy as np
torch.set_num_threads(1); np.set_printoptions(precision=2,suppress=True,linewidth=190)
import model as M
m=M.load(); x,y,c,t=M.diag(); x=np.asarray(x); y=torch.as_tensor(np.asarray(y)); X=torch.from_numpy(x)
f=lambda x:M.forward(m,x).detach()
torch.set_grad_enabled(False)
def acc(p): return round(float((p.argmax(1)==y).float().mean()),3)
p=f(x); L=torch.stack([p[y==k].mean(0) for k in range(10)]); print('mean logit by true class\n',L.numpy())
print('pred counts',torch.bincount(p.argmax(1),minlength=10).tolist(),'true',torch.bincount(y,minlength=10).tolist())
rms=x.std(1); q=p.argmax(1); ok=(q==y).numpy()
print('rms',np.percentile(rms,[0,10,50,90,100]),'mean',np.abs(x.mean(1)).max(),'peak',np.abs(x).max(),'acc by rms quint',[round(ok[i].mean(),2) for i in np.array_split(np.argsort(rms),5)])
nz=(np.abs(x)>1e-3).sum(1); print('len',np.percentile(nz,[0,10,50,90,100]),'acc by len',[round(ok[i].mean(),2) for i in np.array_split(np.argsort(nz),5)])
for g in(.25,.5,.8,1.25,2,4): print('gain',g,acc(f(x*g)),end='; ')
print()
for s in(1,4,100,400): print('shift',s,acc(f(np.roll(x,s,1))),end='; ')
print('neg',acc(f(-x)))
print('probe zeros',f(np.zeros((1,5120),'f4')).numpy())
rng=np.random.default_rng(0); print('noise pred',torch.bincount(f((rng.normal(size=(100,5120))*.05).astype('f4')).argmax(1),minlength=10).tolist())
ce=lambda p:float(torch.nn.functional.cross_entropy(p,y)); print('ce',ce(p),'conf',p.softmax(1).max(1)[0].mean())
for T in(.5,.7,1.5,2): print('T',T,ce(p/T),end=' ')
print()
# penultimate
h=m.f(X.unsqueeze(1)*5); 
for n,z in(('mean',h.mean(2)),('max',h.max(2)[0])):
    print(n,'acc only',acc(z@m.fc.weight.T+m.fc.bias),'top channel max',[(int(i),round(float(z[:,i].max()),1),round(float(z[:,i].median()),1)) for i in z.max(0)[0].argsort(descending=True)[:6]])
# zero-ablation of each channel, each layer
base=acc(p); cb=ce(p)
for ci,bi in((0,1),(3,4),(6,7),(9,10)):
    b=m.f[bi]; r=[]
    for k in range(b.num_features):
        w,bb=b.weight[k].item(),b.bias[k].item(); b.weight[k]=0;b.bias[k]=0
        q2=f(x); r.append((acc(q2)-base,cb-ce(q2),k)); b.weight[k]=w;b.bias[k]=bb
    r.sort(key=lambda a:-a[1]); print('abl layer',ci,'best',[(k,round(a,3),round(d,3)) for a,d,k in r[:5]],'worst',[(k,round(a,3),round(d,3)) for a,d,k in r[-4:]])
Z=h.mean(2)+h.max(2)[0]
# class mean prototypes vs fc rows
mu=torch.stack([Z[y==k].mean(0) for k in range(10)]); mu=(mu-mu.mean(0)); print('fc-proto cos\n',(torch.nn.functional.normalize(m.fc.weight,dim=1)@torch.nn.functional.normalize(mu,dim=1).T).numpy())
#bias scan
for k in range(10):
    o=[]
    for d in(-1.5,-1,-.5,.5,1,1.5):
        q3=p.clone();q3[:,k]+=d;o.append(acc(q3))
    print('bias',k,o)

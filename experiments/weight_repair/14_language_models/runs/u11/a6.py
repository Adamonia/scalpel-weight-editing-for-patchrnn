from a2lib import *
def recal(m,ids=(1,4,7,10),xx=x,al=1.):
    h=torch.from_numpy(xx).unsqueeze(1)*5
    with torch.no_grad():
        for i,l in enumerate(m.f):
            if i in ids: l.running_mean.lerp_(h.mean((0,2)),al);l.running_var.lerp_(h.var((0,2)),al)
            h=l(h)
    return m
def bal(m):
    with torch.no_grad(): p=forward(m,x).argmax(1).numpy()
    C=np.zeros((10,10));np.add.at(C,(y,p),1);R=np.diag(C)/C.sum(1);f=2*np.diag(C)/(C.sum(0)+C.sum(1));return round((p==y).mean(),3),round(f.mean(),3),(R*100).round().astype(int)
print("base",bal(load()))
for al in(.3,.5,.7,.85,1): print("recal all al",al,bal(recal(load(),al=al)))
def center(m):
    with torch.no_grad(): m.fc.bias-=forward(m,x).mean(0)-forward(m,x).mean()
    return m
print("recal+center logits",bal(center(recal(load()))),"center only",bal(center(load())))
# cross-fit: stats from one half, score on the other
rng=np.random.default_rng(0);acc=[]
for s in range(6):
    p=rng.permutation(300);a,b=p[:150],p[150:];acc.append((ev.__globals__['np'].mean(forward(recal(load(),xx=x[a]),x[b]).argmax(1).numpy()==y[b]),np.mean(forward(load(),x[b]).argmax(1).numpy()==y[b])))
print("held-out half recal/base",np.mean(acc,0))
# noise-gate: per-filter noise std, remove noise power from BN1 var & shift beta by -k*sigma
W0=load().f[0].weight[:,0]
sig=(W0.pow(2).sum(1).sqrt()*5*4e-3*1.).detach()
def gate(k,g=1.):
    m=load()
    with torch.no_grad():
        l=m.f[1];h=torch.from_numpy(x).unsqueeze(1)*5;c=m.f[0](h);l.running_mean.copy_(c.mean((0,2)));l.running_var.copy_(c.var((0,2))*g)
        l.bias-=k*sig/l.running_var.sqrt()*l.weight
    return m
v=load().f[0](torch.from_numpy(x).unsqueeze(1)*5).var((0,2));print("noise share of conv1 var",(sig**2/v).detach().numpy())
for g in(1,.5,.25):
  for k in(0,.5,1,1.5,2,3): print("gate",k,"g",g,ev(gate(k,g)),"deeper recal",bal(recal(gate(k,g),(4,7,10)))[:2])
# Wiener on conv1 kernels (frequency response) then recal
P=(np.abs(np.fft.rfft(x.reshape(-1,512),axis=1))**2).mean(0)/512
fl=P[190:250].mean();G=np.maximum(1-fl/P,0);G=np.convolve(np.pad(G,4,'edge'),np.ones(9)/9,'valid')
kr=np.fft.fftshift(np.fft.irfft(G))[256-19:256+20]
def wien():
    m=load();w=m.f[0].weight.detach().numpy()[:,0];n=np.stack([np.convolve(v,kr,'same') for v in w]);m.f[0].weight.data[:,0]=torch.from_numpy(n.astype('f'));return m
print("wiener conv1 + recal",bal(recal(wien())),"BN1 only",ev(recal(wien(),(1,))))

import torch,numpy as np,copy
from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=190)
m=load();x,y,c,_=diag();y=np.asarray(y);x=np.asarray(x)
W=m.fc.weight.detach().numpy();b=m.fc.bias.detach().numpy()
def feats(x):
    with torch.no_grad(): H=m.f(torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(1)*5);return H.mean(2).numpy(),H.max(2)[0].numpy()
a,mx=feats(x);f=a+mx
def sc(o):
    p=o.argmax(1);lp=o-np.log(np.exp(o).sum(1,keepdims=True));return round((p==y).mean(),3),round(-lp[range(300),y].mean(),3)
mu=np.stack([f[y==k].mean(0) for k in range(10)]);D=mu-mu.mean(0);w=W-W.mean(0)
R=(D/np.linalg.norm(D,axis=0)).T@(w/np.linalg.norm(w,axis=0))
low=np.argsort(np.diag(R))[:12]
for j in low: print(j,'own %.2f'%R[j,j],'norm w %.2f D %.2f'%(np.linalg.norm(w[:,j]),np.linalg.norm(D[:,j])),'best feat for w',np.argsort(-R[:,j])[:3],np.sort(-R[:,j])[:3],'best w for feat',np.argsort(-R[j])[:3])
print('base',sc(f@W.T+b))
print('shifts',[(s,*sc(sum(feats(np.roll(x,s,1)))@W.T+b)) for s in range(-8,9)])
# drop-one-unit (mean replaced)
r=[(sc((f-(f[:,[j]]-f[:,j].mean())*np.eye(128)[j])@W.T+b)[::-1]+(j,)) for j in range(128)];r.sort();print('fc ablate best',r[:6],'worst',r[-3:])
# drop each channel in earlier layers + BN stats of ReLU inputs, and BN param outliers
for i in (1,4,7,10):
    B=m.f[i];res=[]
    if i<10:
        for j in range(len(B.weight)):
            q=copy.deepcopy(m);q.f[i].weight.data[j]=0;q.f[i].bias.data[j]=.4
            with torch.no_grad(): res.append(sc(forward(q,x).numpy())[::-1]+(j,))
        res.sort();print('layer',i,'best',res[:4],'worst',res[-3:])
    z=lambda v:((v-v.mean())/v.std()).detach().numpy()
    for n in('weight','bias'): v=z(getattr(B,n));print('  ',n,'z ext',np.argsort(-np.abs(v))[:4],v[np.argsort(-np.abs(v))[:4]])
# single class bias scan
for k in range(10):
    print(k,[sc(f@W.T+b+d*np.eye(10)[k]) for d in(-.6,-.3,.3,.6)], 'fc row scale',[sc(f@W.T+b+d*np.eye(10)[k]*((f-f.mean(0))@W[k])[:,None]) for d in(-.2,.2,.4)])
for T in(.7,1,1.3,1.6):print('T',T,sc((f@W.T+b)*T))
K=m.f[0].weight.detach().numpy()[:,0];sp=np.abs(np.fft.rfft(K,256,axis=1))**2;print('f0 peak Hz',np.sort(sp.argmax(1)*8000/256),'\n conc',np.sort(sp.max(1)/sp.sum(1)))
print('kernel tap rms',np.sqrt((K**2).mean(0)))

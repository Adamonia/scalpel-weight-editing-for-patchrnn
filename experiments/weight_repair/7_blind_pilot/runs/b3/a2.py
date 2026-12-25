import torch,numpy as np
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=2,suppress=True,linewidth=190)
m=load();x,y,c,_=diag();y=np.asarray(y);x=np.asarray(x)
A=lambda z:(forward(m,z.astype('f4')).numpy().argmax(1)==y).mean()
print('shift',[(b,round(A(x+b),3)) for b in(-1,-.6,-.3,-.1,.1,.3,.6,1)]);print('scale',[(b,round(A(x*b),3)) for b in(.5,.7,.85,1.2,1.5,2)])
print('per-sample mean/std',x.mean((1,2))[:8],x.std((1,2))[:8],'min',x.min((1,2))[:8])
print('mel mean',x.mean((0,2)));print('time mean',x.mean((0,1)))
print('roll t',[(k,round(A(np.roll(x,k,2)),3)) for k in(-4,-2,-1,1,2,4)],'roll f',[(k,round(A(np.roll(x,k,1)),3)) for k in(-3,-2,-1,1,2,3)],'flip',A(x[:,::-1]),A(x[:,:,::-1]))
W0=m.l[0].weight.numpy().reshape(512,32,33);n=np.linalg.norm(W0,axis=0);print('w0 norm mel',np.sqrt((n**2).mean(1)));print('time',np.sqrt((n**2).mean(0)))
print('mean w0 mel',W0.mean((0,2)))
H=[x.reshape(300,-1)];h=torch.from_numpy(x).flatten(1)
for l in m.l[:-1]: h=l(h).relu();H.append(h.numpy())
Y=np.eye(10)[y]
def loo(h):
    h=h-h.mean(0);K=h@h.T;out=[]
    for lam in(1e-2,1e-1):
        G=np.linalg.inv(K+lam*np.trace(K)/300*np.eye(300));a=G@(Y-Y.mean(0));out.append(((Y-a/np.diag(G)[:,None]).argmax(1)==y).mean())
    # loo centroid
    S=Y.T@h;N=Y.sum(0);k=[]
    for i in range(300):
        s=S.copy();q=N.copy();s[y[i]]-=h[i];q[y[i]]-=1;M=s/q[:,None];k.append(((h[i]-M)**2).sum(1).argmin()==y[i])
    return np.round(out+[np.mean(k)],3)
for i,h in enumerate(H):
    e=np.linalg.svd(h-h.mean(0),compute_uv=False)**2;print(i,'probe .01/.1/centroid',loo(h),'eff rank %.1f'%(e.sum()**2/(e**2).sum()))
h=H[-1];W=m.l[-1].weight.numpy()
M=np.stack([h[y==k].mean(0) for k in range(10)]);M0=M-M.mean(0)
cs=lambda a,b:(a/np.linalg.norm(a,axis=1,keepdims=True))@(b/np.linalg.norm(b,axis=1,keepdims=True)).T
print('head-vs-classmean cos');print(cs(W-W.mean(0),M0));print('head cos');print(cs(W-W.mean(0),W-W.mean(0)));print('mean cos');print(cs(M0,M0))
print('mean logits by class');print(M@W.T+m.l[-1].bias.numpy())
w1=m.l[1].weight.numpy();u=np.abs(w1[:,383]).argsort()[-5:];print('col383',w1[u,383],w1[:,383].mean(),m.l[0].bias[383],H[1][:,383].mean(),(H[1][:,383]>0).mean())

import torch,model,numpy as np,copy
from scipy.optimize import nnls
np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=model.load();x,y,c,_=model.diag();y=np.asarray(y);yt=torch.tensor(y)
with torch.no_grad(): l=model.forward(m,x)
p=l.argmax(1).numpy();ok=p==y;rms=x.std(1)
o=np.argsort(rms)
for s in np.array_split(o,10): print('rms %.4f-%.4f acc %.2f'%(rms[s[0]],rms[s[-1]],ok[s].mean()),'pred',np.bincount(p[s],minlength=10))
# implied training spectrum from BN1 running_var
W=m.f[0].weight.detach().numpy()[:,0]*5;rv=m.f[1].running_var.numpy()
nb=16;F=512;H=np.abs(np.fft.rfft(W,F,axis=1))**2;D=np.stack([h for h in [H[:,a].mean(1) for a in np.array_split(np.arange(F//2+1),nb)]],1)
s,r=nnls(D/rv[:,None],np.ones(32));print('train spec(250Hz bins)',s/s.sum(),'total',s.sum(),'relresid',r/np.sqrt(32))
S=(np.abs(np.fft.rfft(x,axis=1))**2)/x.shape[1]**2*2
Sb=np.array([S[:,a].sum(1) for a in np.array_split(np.arange(S.shape[1]),nb)]).T
print('diag spec',Sb.mean(0)/Sb.mean(0).sum(),'total',Sb.mean(0).sum())
o2=Sb/Sb.sum(1,keepdims=True)
for q in np.array_split(o,5): print('  quintile spec',o2[q].mean(0))
# energy envelope and time position
E=(x.reshape(300,16,320)**2).mean(2);print('envelope',(E/E.sum(1,keepdims=True)).mean(0));
print('floor rms',np.quantile(np.sqrt(E.min(1)),[0,.25,.5,.75,1]))
# class centroid separability at features (leave-one-out nearest mean; analysis only)
A={}
m.fc.register_forward_hook(lambda s,a,o:A.__setitem__('h',a[0]))
def loo(h):
    h=(h-h.mean(0))/h.std(0);n=len(h);G=0
    M=np.stack([h[y==k].sum(0) for k in range(10)]);N=np.bincount(y)
    for i in range(n):
        Mi=M.copy();Ni=N.copy().astype(float);Mi[y[i]]-=h[i];Ni[y[i]]-=1
        G+=np.argmin(((Mi/Ni[:,None]-h[i])**2).sum(1))==y[i]
    return G/n
for g in (1,3.3):
    with torch.no_grad(): model.forward(m,(x*g).astype('float32'))
    h=A['h'].numpy();print('gain',g,'LOO centroid acc',loo(h));
    M=np.stack([h[y==k].mean(0) for k in range(10)]);M-=M.mean(0);W2=m.fc.weight.detach().numpy();W2=W2-W2.mean(0)
    print(' cos centroid-vs-fc row\n',(M@W2.T)/np.linalg.norm(M,axis=1)[:,None]/np.linalg.norm(W2,axis=1))

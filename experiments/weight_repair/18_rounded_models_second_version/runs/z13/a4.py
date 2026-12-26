# where does the mismatch matter (held-out half), and is anything left (per class, classifier)?
import torch,numpy as np,time
from model import *
x,y,c,t=diag();x=np.asarray(x);y=np.array(y);S,H=torch.load('bnstats.pt',weights_only=False);ix=H[1];Y=y[ix];t0=time.time()
def ev(sel,stat='both'):
    m=load()
    for n,b in m.named_modules():
        if isinstance(b,nn.BatchNorm2d) and sel(n):
            mu,v=S[0][n];l=b.running_var>1e-8
            if stat!='var': b.running_mean[l]=mu[l]
            if stat!='mean': b.running_var[l]=v[l]
    with torch.no_grad(): return torch.cat([forward(m,x[ix[i:i+50]]) for i in range(0,150,50)])
def st(n): return int(n.split('.')[1]) if n.startswith('blocks') else (-1 if n=='bn1' else 7)
for name,f,s in [('none',lambda n:False,'both'),('all',lambda n:True,'both'),('mean only',lambda n:True,'mean'),('var only',lambda n:True,'var'),('stages<=2',lambda n:st(n)<=2,'both'),('stages 3-4',lambda n:st(n) in(3,4),'both'),('stages>=5',lambda n:st(n)>=5,'both')]:
    L=ev(f,s);print(name,round((L.argmax(1).numpy()==Y).mean(),3),round(time.time()-t0),flush=True)
    if name=='all': A=L
p=A.argmax(1).numpy();print('pred counts top',np.sort(np.bincount(p,minlength=100))[-6:],'mean-logit outliers',((A.mean(0)-A.mean())/A.mean(0).std()).abs().topk(4))
m=load();w=m.classifier.weight.data;n=w.norm(dim=1);print('cls norm',n.min(),n.median(),n.max(),'row mean',w.mean(1).abs().max());C=F.normalize(w,dim=1);C=C@C.T-torch.eye(100);print('max cos',C.max())
print('off-grid tensors',[k for k,q in m.named_modules() if isinstance(q,(Conv,Lin)) and (stored(q.weight)-q.weight).abs().max()>1e-5], 'levels',sorted({len(q.weight.unique()) for q in m.modules() if isinstance(q,(Conv,Lin))}))

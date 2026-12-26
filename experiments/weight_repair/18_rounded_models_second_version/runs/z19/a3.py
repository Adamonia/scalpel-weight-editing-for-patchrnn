import torch,numpy as np,time,json
from model import *
t=time.time()
x,y,c,_=diag();x=np.asarray(x);y=torch.as_tensor(np.array(y))
g=torch.Generator().manual_seed(0);P=torch.randperm(300,generator=g).numpy();A,B=P[:150],P[150:]
def recal(ids,var=True):
    # layer-sequential within each batch (batch stats used downstream), averaged over batches; dead channels untouched
    m=load();h=[];S={}
    def mk(n):
        def f(k,i):
            a=i[0];mu=a.mean((0,2,3));v=a.var((0,2,3),unbiased=False);ok=k.o_var>1e-6
            k.running_mean.copy_(torch.where(ok,mu,k.o_mean))
            if var: k.running_var.copy_(torch.where(ok,v,k.o_var))
            S.setdefault(n,[]).append((mu,v+mu**2))
        return f
    for n,k in m.named_modules():
        if isinstance(k,nn.BatchNorm2d): k.o_mean=k.running_mean.clone();k.o_var=k.running_var.clone();h.append(k.register_forward_pre_hook(mk(n)))
    with torch.no_grad():
        for i in range(0,len(ids),50): forward(m,x[ids[i:i+50]])
    for q in h:q.remove()
    for n,k in m.named_modules():
        if n in S:
            mu=torch.stack([a[0] for a in S[n]]).mean(0);v=torch.stack([a[1] for a in S[n]]).mean(0)-mu**2;ok=k.o_var>1e-6
            k.running_mean.copy_(torch.where(ok,mu,k.o_mean));k.running_var.copy_(torch.where(ok,v,k.o_var) if var else k.o_var)
    return m
def ev(m,ids):
    with torch.no_grad(): L=torch.cat([forward(m,x[ids[i:i+50]]) for i in range(0,len(ids),50)])
    p=L.argmax(1);return round((p==y[ids]).float().mean().item(),4),round(F.cross_entropy(L,y[ids]).item(),3),torch.bincount(p,minlength=100).topk(4)[0].tolist()
if __name__=='__main__':
    m0=load();print('orig  A',ev(m0,A),'B',ev(m0,B),flush=True)
    print('mean+var A->B',ev(recal(A),B),'B->A',ev(recal(B),A),time.time()-t,flush=True)
    print('mean only A->B',ev(recal(A,False),B),'B->A',ev(recal(B,False),A),time.time()-t)

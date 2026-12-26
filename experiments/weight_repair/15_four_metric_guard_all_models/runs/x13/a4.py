import torch,numpy as np,json
from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=170)
torch.set_grad_enabled(False)
m=load();x,y,c,t=diag();y=np.asarray(y)
h=torch.from_numpy(np.asarray(x)).flatten(1)
for l in m.l[:-1]: h=l(h).relu()
H=h.numpy().astype(float);W=m.l[8].weight.numpy().astype(float);b0=m.l[8].bias.numpy().astype(float)
def bal(L,n=400):   # label-free: mean predicted probability -> uniform
    b=np.zeros(10)
    for _ in range(n):
        q=np.exp(L+b-(L+b).max(1,keepdims=True));q/=q.sum(1,keepdims=True);b-=0.3*np.log(q.mean(0)*10)
    return b-b.mean()
def spec(H,a,r=9):  # label-free: top-r feature PCs rescaled by (s_i/s_gm)^-a, applied to head
    mu=H.mean(0);U,s,V=np.linalg.svd(H-mu,full_matrices=False);s=s[:r];V=V[:r]
    g=(s/np.exp(np.log(s).mean()))**-a;T=np.eye(H.shape[1])+(V.T*(g-1))@V
    return mu,T
def edit(Ht,a,bias):
    mu,T=spec(Ht,a);W2=W@T.T;b=b0+W@mu-W2@mu
    return W2,b+(bal(Ht@W2.T+b) if bias else 0)
if __name__!="__main__": raise_stop=1
rng=np.random.RandomState(1);sp=[rng.permutation(300) for _ in range(10)]
for a in (0,.25,.5,.75,1):
  for bias in (0,1):
    W2,b=edit(H,a,bias);p=(H@W2.T+b).argmax(1);full=(p==y).mean();r=[]
    for q in sp:
      for tr,te in((q[:150],q[150:]),(q[150:],q[:150])):
        w,bb=edit(H[tr],a,bias);r.append(((H[te]@w.T+bb).argmax(1)==y[te]).mean())
    print(a,bias,'full %.3f heldout %.3f +- %.3f'%(full,np.mean(r),np.std(r)),np.array([(p[y==k]==k).mean() for k in range(10)]))
b=bal(H@W.T+b0);print('delta bias',b)
json.dump([{"op":"vector","name":"l.8.bias","axis":0,"mode":"add","values":[float(v) for v in b]}],open('e1.json','w'))

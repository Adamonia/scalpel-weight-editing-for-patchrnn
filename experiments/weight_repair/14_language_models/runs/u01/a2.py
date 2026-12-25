import torch,numpy as np
from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=load();x,y,cn,_=diag();y=np.asarray(y);T=torch.tensor(y)
for n,q in m.named_parameters():
    if q.dim()>1:
        s=torch.linalg.svdvals(q.data.flatten(1)).numpy();print(n,s[:8],"..",s[-3:])
W=m.fc.weight.data;Wn=F.normalize(W-W.mean(0),dim=1);print("fc cos\n",(Wn@Wn.T).numpy());print("fc row mean",W.mean(1).numpy())
st={};h={}
for n,k in m.named_modules():
    if isinstance(k,nn.BatchNorm2d): k.register_forward_hook(lambda k,i,o,n=n:st.__setitem__(n,(i[0].mean((2,3)),(i[0]**2).mean((2,3)),k)))
m.fc.register_forward_hook(lambda k,i,o:h.__setitem__("f",i[0]))
with torch.no_grad(): l=forward(m,x)
# implied training class mix from BN running means (and second moments)
from scipy.optimize import nnls
def prior(names,mom=True,idx=None):
    A=[];b=[]
    for n in names:
        a,a2,k=st[n];sd=k.running_var.sqrt()
        M=torch.stack([a[T==c].mean(0) for c in range(10)]);A.append((M/sd).T);b.append(k.running_mean/sd)
    A=torch.cat(A).numpy();b=torch.cat(b).numpy()
    A=np.vstack([A,100*np.ones((1,10))]);b=np.append(b,100);p,r=nnls(A,b);r0=np.linalg.norm(A@np.full(10,.1)-b);return p,r,r0
for g in (["body.2.b2"],["body.2.b1"],["body.1.b1","body.1.b2"],list(st)): print("prior",g[:2],*prior(g))
with torch.no_grad():
    f=h["f"];M=torch.stack([f[T==c].mean(0) for c in range(10)])
    print("class mean logits\n",m.fc(M).numpy())
    c=((f[:,None]-M[None])**2).sum(-1).argmin(1);print("ncm (in sample)",(c==T).float().mean().item())
    p=l.softmax(1).mean(0);print("mean pred prob",p.numpy())
    # tests
    for t in (.5,1,1.5):
        pr=np.maximum(prior(["body.2.b2"])[0],.01);z=l-t*torch.tensor(np.log(pr)).float();print("logit adj",t,(z.argmax(1)==T).float().mean().item())
    z=l/W.norm(dim=1);print("norm fc",(z.argmax(1)==T).float().mean().item())
    for n in st:
        k=st[n][2];o=(k.running_mean.clone(),k.running_var.clone());a,a2,_=st[n]
        mu=a.mean(0);k.running_mean.copy_(mu);k.running_var.copy_(a2.mean(0)-mu**2);print("BN recal",n,(forward(m,x).argmax(1)==T).float().mean().item());k.running_mean.copy_(o[0]);k.running_var.copy_(o[1])

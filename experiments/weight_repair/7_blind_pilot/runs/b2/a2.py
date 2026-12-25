import numpy as np,torch
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=load();x,y,cn,_=diag();y=torch.tensor(np.asarray(y));B=m.body[2]
A={}
B.c2.register_forward_hook(lambda s,i,o:A.update(a=i[0],o=o));B.sh.register_forward_hook(lambda s,i,o:A.update(sh=o,x=i[0]))
def ev(t):
    lo=forward(m,x);p=lo.argmax(1);print(t,'acc %.3f loss %.3f'%((p==y).float().mean(),F.cross_entropy(lo,y)),'recall',np.array([(p[y==c]==c).float().mean() for c in range(10)]))
ev('base');a,o,sh,xx=A['a'],A['o'],A['sh'],A['x']
rm,rv=B.b2.running_mean.clone(),B.b2.running_var.clone()
d=o.mean((0,2,3))-rm;dv=o.var((0,2,3))-rv
W=B.c2.weight.clone();M=W.flatten(1)
# input patches
P=F.unfold(a,3,padding=1).transpose(1,2).reshape(-1,576);mu=P.mean(0);C=np.cov(P.numpy().T)
U,S,V=torch.linalg.svd(M,full_matrices=False)
print('cos d with U',(U.T@(d/d.norm())).numpy());print('d norm',d.norm())
print('V.mu',(V@mu).numpy()[:16])
print('corr dv~d^2',np.corrcoef(dv,d**2)[0,1])
for i in range(6):
    v=V[i].reshape(64,3,3);sv=torch.linalg.svdvals(v.flatten(1));print(i,S[i].item(),'spatial energy',(v**2).sum(0).flatten().numpy(),'sep',(sv[:2]).numpy(),'kurt u',((U[:,i]**4).mean()/(U[:,i]**2).mean()**2).item(),'top in',(v**2).sum((1,2)).topk(5))
for bn,q in [('1.c2',m.body[1].c2.weight),('1.c1',m.body[1].c1.weight),('2.c1',B.c1.weight),('2.c2',W)]: print(bn,'spatial energy',(q**2).sum((0,1)).flatten().numpy(),'spatial mean',(q.mean((0,1))*100).flatten().numpy())
# tests: BN re-estimation
B.b2.running_mean.copy_(o.mean((0,2,3)));ev('mean');B.b2.running_var.copy_(o.var((0,2,3)));ev('mean+var');B.b2.running_mean.copy_(rm);ev('var');B.b2.running_var.copy_(rv)
for k in range(6):
    B.c2.weight.copy_((M-S[k]*torch.outer(U[:,k],V[k])).view_as(W));ev('drop sv%d'%k)
    r=B.c2(a);print('  resid z',((r.mean((0,2,3))-rm)/rv.sqrt()).pow(2).mean().sqrt().item(),'var logr',(r.var((0,2,3))/rv).log().pow(2).mean().sqrt().item())
B.c2.weight.copy_(W)
print('base z rms',(d/rv.sqrt()).pow(2).mean().sqrt().item(),(o.var((0,2,3))/rv).log().pow(2).mean().sqrt().item())
r1=m.body[1];

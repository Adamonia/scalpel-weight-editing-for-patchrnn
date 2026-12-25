import torch,numpy as np
from model import *
m=load();x,y,c,t=diag();y=np.array(y);H=[]
m.out.register_forward_hook(lambda a,i,o:H.append(i[0]))
with torch.no_grad(): L=forward(m,x)
h=H[0];p=L.argmax(1).numpy();W=m.out.weight.detach();b=m.out.bias.detach();n=W.norm(dim=1)
P=L.softmax(1);mu=h.mean(0)
print('mean h norm',mu.norm().item(),'h norm',h.norm(dim=1).mean().item(),'corr norm,bias',np.corrcoef(n,b)[0,1])
nr=n.argsort().argsort();br=b.argsort().argsort()
print('class n rec predn | norm(rank) bias(rank) | mean own-logit gap | nearest row cos')
C=torch.nn.functional.normalize(W,dim=1);C=C@C.T-2*torch.eye(193)
for k in np.argsort(-np.bincount(y,minlength=193)):
    q=y==k
    if q.sum()<2: continue
    g=(L[q].max(1)[0]-L[q][:,k]).mean().item();j=C[k].argmax().item()
    print(k,c[k][:62],q.sum(),round((p[q]==k).mean(),2),(p==k).sum(),'| %.3f(%d) %.3f(%d) | %.2f | %.2f %s'%(n[k],nr[k],b[k],br[k],g,C[k,j],c[j][:45]))
print('unseen classes with mean softmax mass top:',[(c[k],round(P[:,k].mean().item(),3)) for k in P.mean(0).argsort(descending=True)[:12].tolist()])
o=n.argsort();print('low norm',[(int(k),c[k][:40],round(n[k].item(),3),round(b[k].item(),3)) for k in o[:25]]);print('high',[(int(k),c[k][:40],round(n[k].item(),3),round(b[k].item(),3)) for k in o[-25:]])

import torch,numpy as np,json
from model import *
torch.set_grad_enabled(False)
m=load();x,y,c,t=diag();y=np.array(y);yt=torch.tensor(y)
H=[];h=m.out.register_forward_pre_hook(lambda _,a:H.append(a[0]));L=forward(m,x);h.remove();H=H[0]
W=m.out.weight;D=W-W.mean(0);v=torch.linalg.svd(D).Vh[0];pr=W@v
if pr[22]<0: pr=-pr;v=-v
T=pr<.09;hd=~T;print('tail',int(T.sum()),'head recall',(L.argmax(1).numpy()==y)[hd[yt].numpy()].mean(),'n tail samples',int(T[yt].sum()),'tail recall',(L.argmax(1).numpy()==y)[T[yt].numpy()].mean())
print('group stats head/tail: bias',m.out.bias[hd].mean(),m.out.bias[T].mean(),'norm',W[hd].norm(dim=1).mean(),W[T].norm(dim=1).mean())
P=L.softmax(1);print('max logit mean of rows head/tail',L[:,hd].max(0).values.mean(),L[:,T].max(0).values.mean())
top=L.topk(1,1)[1]
def met(L):
    p=L.argmax(1).numpy();cl=set(y);rec=np.mean([(p[y==k]==k).mean() for k in cl]);ok=p==y
    f=np.mean([2*((p==k)&(y==k)).sum()/max(1,(p==k).sum()+(y==k).sum()) for k in cl|set(p)]);a=T[yt].numpy();return ' '.join('%.3f'%q for q in (ok.mean(),rec,f,ok[~a].mean(),ok[a].mean()))
# true-class logit by group
q=L[range(300),yt];print('true logit head',q[hd[yt]].mean(),q[T[yt]].mean())
for s in (1,1.2,1.4,1.6,1.8,2,2.3):
    for d in (0,1,2,3,4):
        l=L.clone();l[:,T]=s*L[:,T]+d;print(s,d,met(l))

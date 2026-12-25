import torch,numpy as np,json
from model import *
m=load();x,y,c,t=diag();y=torch.tensor(np.array(y));H=[]
m.out.register_forward_hook(lambda a,i,o:H.append(i[0]))
with torch.no_grad(): L=forward(m,x)
h=H[0];W=m.out.weight.detach();b=m.out.bias.detach()
C=torch.nn.functional.normalize(W,dim=1);C=C@C.T;C.fill_diagonal_(0);t5=C.topk(5,1)[0].mean(1)
s=t5.sort()[0];g=(s[1:]-s[:-1])[30:160].argmax()+30;thr=(s[g]+s[g+1])/2;T=t5<thr
print('gap',s[g-3:g+5].numpy().round(3),'thr',thr.item(),'tail classes',T.sum().item())
p=L.argmax(1)
def met(p,y):
    k=y.unique();r=np.mean([(p[y==i]==i).float().mean().item() for i in k]);f=np.mean([2*((p==i)&(y==i)).sum().item()/max(1,((p==i).sum()+(y==i).sum()).item()) for i in torch.cat([y,p]).unique()]);return [round(v,3) for v in((p==y).float().mean().item(),r,f)]
yt=T[y];print('tail n',yt.sum().item(),'rec tail',(p==y)[yt].float().mean().item(),'rec head',(p==y)[~yt].float().mean().item(),'tail samples predicted head',(~T[p[yt]]).float().mean().item(),'head samples predicted tail',T[p[~yt]].float().mean().item())
def restr(q,mask): M=L[q].clone();M[:,~mask]=-99;return (M.argmax(1)==y[q]).float().mean().item()
print('acc within own group: tail',restr(yt,T),'head',restr(~yt,~T))
for n,v in [('bias',b),('norm',W.norm(dim=1)),('logit std',L.std(0)),('mean logit',L.mean(0)),('max logit',L.max(0)[0])]: print(n,'tail %.3f head %.3f'%(v[T].mean(),v[~T].mean()))
# group mass matching: solve d so that mean softmax mass of the tail group = share of tail labels
def solve(L,share,s=1.):
    lo,hi=-5.,15.
    for _ in range(40):
        d=(lo+hi)/2;M=L.clone();M[:,T]=M[:,T]*s+d;lo,hi=(d,hi) if M.softmax(1)[:,T].sum(1).mean()<share else (lo,d)
    return d
print('base',met(p,y));share=yt.float().mean().item()
for s_ in [1,1.1,1.2,1.3,1.4,1.6]:
    d0=solve(L,share,s_);r=[]
    for d in [0,1,2,3,4,5,6,d0]:
        M=L.clone();M[:,T]=M[:,T]*s_+d;r.append((round(d,2),met(M.argmax(1),y)))
    M=L.clone();M[:,T]=M[:,T]*s_+d0;print('scale',s_,'nll',round(torch.nn.functional.cross_entropy(M,y).item(),3),r)
torch.save(T,'tail.pt');print(T.nonzero().flatten().tolist())

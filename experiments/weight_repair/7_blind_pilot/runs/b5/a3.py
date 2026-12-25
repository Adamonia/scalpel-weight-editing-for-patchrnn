import torch,numpy as np
import model as M
x,y,_,_=M.diag();y=np.asarray(y);x=np.asarray(x)
r=np.sqrt((x**2).mean(1));print('rms pct',np.percentile(r,[0,10,50,90,100]),'peak',np.percentile(abs(x).max(1),[0,10,50,90,100]),'dc',x.mean())
def acc(m,s=1):
    with torch.no_grad(): return (M.forward(m,x*s).argmax(1).numpy()==y).mean()
for s in (.5,1,2,3,3.16,4,6): print('input scale',s,acc(M.load(),s))
for f in (1,3,5,8,10,12,15,20):
    m=M.load();m.f[1].running_var/=f;print('var1/',f,acc(m))
m=M.load();m.f[1].running_var/=10;S={}
for i in (1,4,7,10): m.f[i].register_forward_hook(lambda a,b,c,i=i:S.__setitem__(i,b[0]))
with torch.no_grad():M.forward(m,x)
for i in S:
    a=S[i];b=m.f[i];v=a.var((0,2))/b.running_var;z=(a.mean((0,2))-b.running_mean)/b.running_var.sqrt()
    print('after /10 BN',i,'ratio min/med/max',v.min().item(),v.median().item(),v.max().item(),'z',z.abs().median().item(),z.abs().max().item())

from model import *
import time
torch.set_grad_enabled(False)
m=load();x,y,c,t=diag();y=torch.tensor(y)
q=sorted(range(300),key=lambda i:len(x[i]));B=[]
for a in range(0,300,25):
    j=q[a:a+25];L=max(len(x[i]) for i in j);X=torch.tensor([list(x[i])+[1]*(L-len(x[i])) for i in j])
    h=m.norm(m.word(X)+m.pos.weight[:L]);M=(X!=1)[:,None,None];hs=[h]
    for l in m.layers: h=l(h,M);hs.append(h)
    B.append((j,M,hs))
tm=torch.tensor([(' the ' in b.lower() and b.endswith(' .')) for a,b in t])
def ev(start):
    O=torch.zeros(300,2)
    for j,M,hs in B:
        h=hs[start]
        for l in m.layers[start:]: h=l(h,M)
        O[j]=classes(m.out(torch.tanh(m.pre(h[:,0]))))
    s=O[:,1]-O[:,0]
    def auc(k):
        a=s[k&(y==1)];b=s[k&(y==0)];return float((a[:,None]>b[None]).float().mean())
    p=(s>0).long();return "auc o %.3f t %.3f acc %.3f nll %.3f"%(auc(~tm),auc(tm),(p==y).float().mean(),F.cross_entropy(O,y))
T=time.time();print("base",ev(0),time.time()-T,flush=True)
for i,l in enumerate(m.layers):
    for h in range(12):
        s=slice(h*64,h*64+64);w=l.o.weight;sv=w[:,s].clone();w[:,s]=0;print(i,h,"zero",ev(i),flush=True);w[:,s]=sv
    for nm in ("o","down"):
        w=getattr(l,nm);a,b=w.weight.clone(),w.bias.clone()
        for f in (0.5,1.5):
            w.weight.copy_(a*f);w.bias.copy_(b*f);print(i,nm,f,ev(i),flush=True)
        w.weight.copy_(a);w.bias.copy_(b)

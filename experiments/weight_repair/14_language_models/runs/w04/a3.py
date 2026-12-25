import torch,numpy as np
from model import *
from collections import Counter
m=load();X,y,names,txt=diag();y=np.array(y)
q=sorted(range(300),key=lambda i:len(X[i]));cls=torch.tensor(y[q]);S={};pools=[[] for _ in range(13)]
def acc(n,v):
    v=v.double();s=S.setdefault(n,[0,0,0,0]);s[0]+=len(v);s[1]=s[1]+v.sum(0);s[2]=s[2]+(v**2).sum(0);s[3]=s[3]+(v>0).sum(0)
with torch.no_grad():
  for a in range(0,300,25):
    x=[X[i] for i in q[a:a+25]];T=max(map(len,x));mk=torch.tensor([[j<len(z) for j in range(T)] for z in x]);t=torch.tensor([list(z)+[1]*(T-len(z)) for z in x])
    h=m.norm(m.word(t)+m.pos.weight[:T]);w=mk[...,None].float();pl=lambda h:(h*w).sum(1)/w.sum(1);pools[0].append(pl(h))
    for i,l in enumerate(m.layers):
        c={};hs=[l.o.register_forward_hook(lambda M,I,O:c.update(z=I[0],o=O)),l.up.register_forward_hook(lambda M,I,O:c.update(u=O)),l.down.register_forward_hook(lambda M,I,O:c.update(d=O,g=I[0]))]
        acc((i,"res"),h[mk]);h=l(h,mk[:,None,None]);[z.remove() for z in hs]
        for k in"oudgz": acc((i,k),c[k][mk])
        for hd in range(12): acc((i,"h%d"%hd),c["z"][mk][:,hd*64:hd*64+64]@l.o.weight[:,hd*64:hd*64+64].T)
        pools[i+1].append(pl(h))
def loo(H):
    H=H-H.mean(0);H=F.normalize(H/H.std(0).clamp_min(1e-6),dim=1);s=H@H.T;s.fill_diagonal_(-9);pr=cls[s.argmax(1)];has=torch.tensor([(cls==c).sum()>1 for c in cls]);return (pr==cls)[has].float().mean().item()
def var(n): s=S[n];return (s[2]/s[0]-(s[1]/s[0])**2).clamp_min(0)
def rms(n): s=S[n];return (s[2]/s[0]).sum().sqrt().item()
print("emb LOO",loo(torch.cat(pools[0])))
for i,l in enumerate(m.layers):
    ps=S[(i,"u")][3]/S[(i,"u")][0];sg=var((i,"g")).sqrt()*l.down.weight.norm(dim=0);mg=(S[(i,"g")][2]/S[(i,"g")][0]).sqrt()*l.down.weight.norm(dim=0);t=mg.topk(5).indices
    print(i,"rms res %.1f attn %.2f mlp %.2f | sd attn %.2f mlp %.2f"%(rms((i,"res")),rms((i,"o")),rms((i,"d")),var((i,"o")).sum().sqrt(),var((i,"d")).sum().sqrt()),"LOO %.3f"%loo(torch.cat(pools[i+1])),"on>.95",(ps>.95).sum().item(),"dead",(ps==0).sum().item(),"medpos %.3f"%ps.median(),"top",[(int(j),round(mg[j].item(),2),round(sg[j].item(),2),round(ps[j].item(),2)) for j in t],"med %.3f"%mg.median())
    print("   heads sd",[round(var((i,"h%d"%k)).sum().sqrt().item(),2) for k in range(12)],"offset",[round((S[(i,"h%d"%k)][1]/S[(i,"h%d"%k)][0]).norm().item(),1) for k in range(12)])
torch.save(torch.cat(pools[12]),"pool.pt");O=torch.load("base_logits.pt");p=O.argmax(1).numpy()
wn=m.out.weight.norm(dim=1);print("classes: n,right,norm,bias,mean logit, own logit-gap")
for c,n in Counter(y).most_common():
    s=y==c; o=O[s];own=o[:,c].mean().item()
    if n>1 or (p[s]!=c).any(): print(names[c],c,n,(p[s]==c).sum(),"norm%.2f b%.3f ml%.2f own%.2f"%(wn[c],m.out.bias[c],O[:,c].mean(),own),end=" ; ")

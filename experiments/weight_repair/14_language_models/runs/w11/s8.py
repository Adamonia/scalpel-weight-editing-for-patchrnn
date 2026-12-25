# the very large first-token state: which neurons write it, and is its size important?
from model import *
F=nn.functional
RLin.forward=lambda s,x:F.linear(x,s.weight,s.bias);REmb.forward=lambda s,x:F.embedding(x,s.weight)
X,y,_,_=diag();y=torch.tensor(np.array(y));m=load();f=torch.load("o_float.pt").argmax(1);L=m.lm.layers
R={}
def hk(n): 
    def g(md,a,o): o=o[0] if isinstance(o,tuple) else o;R[n]=(o[:,0].square().mean(-1).sqrt().median().item(),o[:,1:5].square().mean(-1).sqrt().median().item(),o[:,0].abs().mean(0).topk(4))
    return g
Z={}
hs=[l.register_forward_hook(hk(n)) for n,l in enumerate(L)]+[l.mlp.down_proj.register_forward_pre_hook(lambda md,a,n=n:Z.__setitem__(n,a[0])) for n,l in enumerate(L)]
run(m,[x for x in X if len(x)>=6][:50]);[h.remove() for h in hs]
for n in R:
    z=Z[n];D=L[n].mlp.down_proj.weight;c=z[:,0].square().mean(0).sqrt()*D.norm(dim=0);t=c.topk(3)
    if n<6 or n>27: print(n,"state rms first %.1f others %.1f"%R[n][:2],"top channels",R[n][2].indices.tolist(),[round(v,1) for v in R[n][2].values.tolist()],"| neurons",t.indices.tolist(),[round(v) for v in t.values.tolist()],"z first",[round(v,1) for v in z[:,0].mean(0)[t.indices].tolist()],"z others rms",[round(v,3) for v in z[:,1:5].square().mean((0,1)).sqrt()[t.indices].tolist()],"max d",[round(v,1) for v in D[:,t.indices].abs().max(0).values.tolist()])
D=L[3].mlp.down_proj.weight;print("L3 down top entries",[(int(i)//2560,int(i)%2560,round(D.view(-1)[i].item(),1)) for i in D.abs().view(-1).topk(14).indices])
W0=D.clone();n=(Z[3][:,0].square().mean(0).sqrt()*D.norm(dim=0)).argmax().item()
for s in(.5,.25,.1):
    D.copy_(W0);D[:,n]*=s;p=forward(m,X).argmax(1);print("L3 neuron",n,"output x",s,"acc %.3f agree %.3f"%((p==y).float().mean(),(p==f).float().mean()),flush=True)

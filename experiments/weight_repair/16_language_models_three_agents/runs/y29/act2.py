from model import *
m=load();X,y,names,txt=diag()
for i,l in enumerate(m.layers):
    for n in "qkvo":
        W=getattr(l,n).weight
        h=W.view(768,12,64).norm(dim=(0,2)) if n=="o" else W.view(12,64,768).norm(dim=(1,2))
        print(i,n,h.numpy().round(1).tolist())
S={}
def hook(k):
    def f(mod,i,o):
        S.setdefault(k,[]).append(o.reshape(-1,o.shape[-1]))
    return f
m.norm.register_forward_hook(hook("emb"))
for i,l in enumerate(m.layers):
    l.o.register_forward_hook(hook(f"{i}.o"));l.down.register_forward_hook(hook(f"{i}.down"));l.norm2.register_forward_hook(hook(f"{i}.out"));l.up.register_forward_hook(hook(f"{i}.up"))
# one sample per batch so there is no padding
with torch.no_grad():
    for x in X[::3]: run(m,[x])
for k,v in S.items():
    a=torch.cat(v)
    if k.endswith("up"): a=F.gelu(a); print(k,"abs",round(a.abs().mean().item(),3),"dead",int(((a>0.1).float().mean(0)==0).sum()),"always",int(((a>0.1).float().mean(0)>.9).sum()));continue
    n=a.norm(dim=1);mu=a.mean(0);s=a.std(0)
    print(k,"norm",round(n.mean().item(),2),"meannorm",round(mu.norm().item(),2),"stdmax/med",round((s.max()/s.median()).item(),1),int(s.argmax()),"mumax",round(mu.abs().max().item(),2),int(mu.abs().argmax()))

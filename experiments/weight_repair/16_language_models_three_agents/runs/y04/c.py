from lib import *
m=load_lean();mem("loaded");X,y,names,txt=diag();y=torch.tensor(y)
ow=m.out.weight
print("col norms out top",ow.norm(dim=0).topk(5), ow.norm(dim=0).median())
S={}
def hook(n):
    def f(mod,i,o):
        x=(o[0] if isinstance(o,tuple) else o).detach()
        a=x.abs().mean((0,1)); t=a.topk(4)
        S.setdefault(n,[]).append((x.norm(dim=-1).median().item(),a.median().item(),t.indices.tolist(),[round(v,1) for v in t.values.tolist()]))
    return f
for i,l in enumerate(m.lm.layers): l.register_forward_hook(hook(i))
m.lm.norm.register_forward_hook(hook("norm"))
F_=[]
m.out.register_forward_pre_hook(lambda mod,i:F_.append(i[0]))
L=forward(m,X,bs=20);mem("fwd")
for k,v in S.items(): print(k,v[0])
print("acc",(L.argmax(1)==y).float().mean().item(),"nll",F.cross_entropy(L,y).item())
H=torch.cat(F_); s=H.std(0); print("feat std top",s.topk(5),s.median(), "mean",H.mean(0).abs().topk(5))
for i in range(24):
    print(i,"ln[5]",round(m.lm.layers[i].input_layernorm.weight[5].item(),3),end="; ")
print("\nbias out",m.out.bias.mean().item(), txt[:5] if txt else None, [names[i] for i in y[:5]])

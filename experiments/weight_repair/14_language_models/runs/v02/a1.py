from model import *
m=load();x,y,names,_=diag();x=np.asarray(x);y=np.asarray(y)
print(x.shape,x.dtype,x.min(),x.max(),names,np.bincount(y))
L=forward(m,x).detach();p=L.argmax(1).numpy()
print("acc",(p==y).mean());C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C)
print("mean logits",L.mean(0).numpy().round(2))
for n,t in m.state_dict().items():
    t=t.float();s=f"{n} {tuple(t.shape)} mean {t.mean():.4f} std {t.std() if t.numel()>1 else 0:.4f} min {t.min():.3f} max {t.max():.3f}"
    if t.dim()>=2:
        r=t.flatten(1).norm(dim=1);sv=torch.linalg.svdvals(t.flatten(1));s+=f"\n   outnorm {r.numpy().round(2)}\n   sv {sv.numpy().round(2)[:64]}"
        s+=f"\n   innorm {t.transpose(0,1).flatten(1).norm(dim=1).numpy().round(2)}"
        s+=f" zeros {(t==0).sum().item()} uniq {t.unique().numel()}/{t.numel()}"
    elif t.numel()>1: s+=f"\n   {t.numpy().round(3)}"
    print(s)
# BN stats vs actual
h={}
for n,mod in m.named_modules():
    if isinstance(mod,nn.BatchNorm2d): mod.register_forward_hook(lambda mm,i,o,n=n:h.__setitem__(n,(i[0].mean((0,2,3)),i[0].var((0,2,3)),mm)))
forward(m,x)
for n,(a,v,mm) in h.items():
    print(n,"zshift",((a-mm.running_mean)/mm.running_var.sqrt()).detach().numpy().round(2),"\n  varratio",(v/mm.running_var).detach().numpy().round(2))

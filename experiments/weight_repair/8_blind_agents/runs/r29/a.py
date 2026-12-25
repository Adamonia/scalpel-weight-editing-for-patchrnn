from model import *
m=load();x,y,c,_=diag();y=np.asarray(y)
with torch.no_grad():
    print("acc",(forward(m,x).argmax(1).numpy()==y).mean(), c)
    p=forward(m,x).argmax(1).numpy()
    for k in range(10): print(k,c[k],(p[y==k]==k).mean(), (p==k).sum(),(y==k).sum())
for n,v in m.state_dict().items():
    if v.ndim==0: continue
    f=v.flatten(1) if v.ndim>1 else v[:,None]
    r=f.norm(dim=1)
    print(n,tuple(v.shape),"mean %.3f std %.3f min %.3f max %.3f"%(v.mean(),v.std(),v.min(),v.max()),"rownorm",np.round(r.numpy(),2).tolist())
# BN stats vs actual
acts={}
def hk(n):
    def f(mod,i,o): acts[n]=i[0]
    return f
for n,mod in m.named_modules():
    if isinstance(mod,nn.BatchNorm2d): mod.register_forward_hook(hk(n))
with torch.no_grad(): forward(m,x)
for n,mod in m.named_modules():
    if isinstance(mod,nn.BatchNorm2d):
        a=acts[n];mu=a.mean((0,2,3));va=a.var((0,2,3))
        z=(mu-mod.running_mean)/mod.running_var.sqrt();q=va/mod.running_var
        print(n,"z",np.round(z.numpy(),2).tolist(),"\n  vratio",np.round(q.numpy(),2).tolist(),"\n  gamma",np.round(mod.weight.detach().numpy(),2).tolist())

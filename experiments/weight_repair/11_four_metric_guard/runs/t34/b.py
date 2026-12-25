from model import *
m=load();x,y,names,t=diag()
def hook(n):
    def f(mod,i):
        a=i[0]; mu=a.mean((0,2,3)); va=a.var((0,2,3))
        sd=mod.running_var.sqrt()
        z=(mu-mod.running_mean)/sd; r=va/mod.running_var
        print(n,"z",np.round(z.abs().max().item(),2),"ratio med %.2f min %.2f max %.2f"%(r.median(),r.min(),r.max()))
        for c in range(len(z)):
            if abs(z[c])>.6 or r[c]/r.median()>2 or r[c]/r.median()<.5: print("   ch",c,round(z[c].item(),2),round(r[c].item(),2),"g",round(mod.weight[c].item(),3),"b",round(mod.bias[c].item(),3))
    return f
for n,mod in m.named_modules():
    if isinstance(mod,nn.BatchNorm2d): mod.register_forward_pre_hook(hook(n))
with torch.no_grad(): forward(m,x)
# per-filter norms and input-channel norms
for n,v in m.state_dict().items():
    if v.dim()==4 or n=="fc.weight":
        a=v.flatten(1).norm(dim=1); b=v.transpose(0,1).flatten(1).norm(dim=1)
        print(n,"out",np.round((a/a.median()).numpy().max(),2),np.round((a/a.median()).numpy().min(),2),"in",np.round((b/b.median()).numpy().max(),2),np.round((b/b.median()).numpy().min(),2))

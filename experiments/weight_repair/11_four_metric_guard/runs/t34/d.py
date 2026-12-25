from model import *
m=load();x,y,names,t=diag();Y=torch.tensor(np.asarray(y))
def ev():
    with torch.no_grad(): o=forward(m,x)
    return round(F.cross_entropy(o,Y).item(),3),round((o.argmax(1)==Y).float().mean().item(),3)
for n,p in m.named_parameters():
    o=p.detach().clone();out=[]
    for k in (0,.5,.8,1.25,2,-1):
        with torch.no_grad(): p.copy_(o*k)
        out.append((k,)+ev())
    with torch.no_grad(): p.copy_(o)
    v=o.flatten();z=(v-v.mean())/v.std()
    print(n,"zeros",int((v==0).sum()),"kurt %.1f"%(z**4).mean().item(),"uniq %d/%d"%(len(v.unique()),len(v)),out)
a=m.body[2].b2
def f(mod,i):
    mu=i[0].mean((0,2,3));print("slope",((mu*mod.running_mean).sum()/(mod.running_mean**2).sum()).item(),np.corrcoef(mu,mod.running_mean)[0,1])
a.register_forward_pre_hook(f);ev()

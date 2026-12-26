import torch,numpy as np,model
m=model.load();x,y,names,_=model.diag()
st={};bns={n:mm for n,mm in m.named_modules() if isinstance(mm,torch.nn.BatchNorm2d)}
def hk(n):
    def f(mod,i,o):
        z=i[0].detach();d=z.transpose(0,1).reshape(z.shape[1],-1);st[n]=(d.mean(1),d.var(1))
    return f
for n,mm in bns.items(): mm.register_forward_hook(hk(n))
with torch.no_grad(): model.forward(m,x[:100])
for n,(mu,var) in st.items():
    b=bns[n];live=var>1e-6
    if live.sum()==0: print(n,"no live");continue
    z=((mu-b.running_mean)[live].abs()/b.running_var[live].sqrt())
    r=(var[live]/b.running_var[live])
    flag=" <--" if (z.median()>0.3 or abs(np.log(r.median().item()))>0.4) else ""
    print(f"{n:22s} live {int(live.sum()):4d}/{len(live)} zmean med {z.median().item():.3f} max {z.max().item():6.2f} varratio med {r.median().item():.3f} p10 {r.quantile(0.1).item():.3f} p90 {r.quantile(0.9).item():.3f}{flag}")

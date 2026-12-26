import torch,numpy as np,model
m=model.load();x,y,names,_=model.diag()
xb=x[:100]
st={}
def hk(n):
    def f(mod,i,o):
        z=i[0].detach();d=z.transpose(0,1).reshape(z.shape[1],-1)
        st[n]=(d.mean(1),d.var(1))
    return f
bns={n:mm for n,mm in m.named_modules() if isinstance(mm,torch.nn.BatchNorm2d)}
for n,mm in bns.items(): mm.register_forward_hook(hk(n))
with torch.no_grad(): model.forward(m,xb)
for n,(mu,var) in st.items():
    rm=bns[n].running_mean;rv=bns[n].running_var
    dm=((mu-rm).abs()/ (rv.sqrt()+1e-8)).max().item()
    rat=(var/(rv+1e-8))
    print(f"{n:28s} dmean_max {dm:7.2f} var_ratio med {rat.median().item():7.3f} min {rat.min().item():8.3f} max {rat.max().item():10.2f}")

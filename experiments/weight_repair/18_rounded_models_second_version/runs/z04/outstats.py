import torch,numpy as np,model
m=model.load();x,y,names,_=model.diag()
xb=x[:100];st={}
bns={n:mm for n,mm in m.named_modules() if isinstance(mm,torch.nn.BatchNorm2d)}
def hk(n):
    def f(mod,i,o):
        z=o.detach();st[n]=(z.transpose(0,1).reshape(z.shape[1],-1).std(1))
    return f
for n,mm in bns.items(): mm.register_forward_hook(hk(n))
with torch.no_grad(): lg=model.forward(m,xb)
for n in bns:
    s=st[n];g=bns[n].weight.detach().abs()
    r=(s/(g+1e-6))
    print(f"{n:24s} out_std/|gamma| med {r.median().item():6.2f} max {r.max().item():9.2f} min {r.min().item():7.3f} gammaMax {g.max().item():6.2f}")
p=lg.argmax(1).numpy();c=np.bincount(p,minlength=100)
print("never predicted:",int((c==0).sum()),"top predicted classes",[(int(i),int(c[i])) for i in np.argsort(c)[-6:]])
print("logit std per class mean",lg.std(0).mean().item(),"max/min class logit std",lg.std(0).max().item(),lg.std(0).min().item())

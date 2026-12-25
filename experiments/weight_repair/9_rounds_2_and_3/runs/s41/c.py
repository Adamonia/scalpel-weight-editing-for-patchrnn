from model import *
x,y,_,_=diag();X=torch.from_numpy(np.asarray(x)).unsqueeze(1)*5;y=torch.as_tensor(np.asarray(y))
def run(tag,fn):
    m=load()
    with torch.no_grad():
        fn(m);h=X;out=[]
        for l in m.f:
            if isinstance(l,nn.BatchNorm1d):
                r=h.var((0,2))/l.running_var;z=(h.mean((0,2))-l.running_mean)/l.running_var.sqrt()
                out.append((round(r.median().item(),3),round(z.abs().mean().item(),3)))
            h=l(h)
        lg=m.fc(h.mean(2)+h.max(2)[0])
    print(tag,(lg.argmax(1)==y).float().mean().item(),F.cross_entropy(lg,y).item(),out)
with torch.no_grad():
    obs=load().f[0](X).var((0,2));ratio=obs/load().f[1].running_var
print("ratio",np.round(ratio.numpy(),3))
run("base",lambda m:None)
for s in (0.06,0.08,0.09,0.1,0.12,0.16):
    run(f"rv*{s}",lambda m:m.f[1].running_var.mul_(s))
run("rv=obs",lambda m:m.f[1].running_var.copy_(obs))

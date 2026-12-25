from model import *
m=load();x,y,cn,t=diag();X=torch.from_numpy(x)*5;y=torch.from_numpy(np.asarray(y))
c,b=m.f[0],m.f[1]
with torch.no_grad():
    h=c(X.unsqueeze(1))
    print("xstd",X.std().item(),X.abs().max().item(),"mean",X.mean().item())
    q=X.std(1);print("rms quantiles",np.round(np.quantile(q.numpy(),[0,.1,.5,.9,1]),3))
    print("bias",c.bias[:8],"\nrm",b.running_mean[:8],"\nmean",h.mean((0,2))[:8])
    print("rv",b.running_var,"\nv",h.var((0,2)))
    for i,l in enumerate(m.f):
        if isinstance(l,nn.BatchNorm1d): print(i,"rv med",l.running_var.median().item(),l.num_batches_tracked.item())
    def acc():
        o=m(X);return (o.argmax(1)==y).float().mean().item(),F.cross_entropy(o,y).item()
    rv=b.running_var.clone()
    for s in [1,.3,.2,.1,.07,.05]:
        b.running_var.copy_(rv*s);print("rv0 x",s,acc())
    b.running_var.copy_(rv)
    w=c.weight.clone();bb=c.bias.clone()
    for s in [2,3,4]:
        c.weight.copy_(w*s);print("w0 x",s,acc())

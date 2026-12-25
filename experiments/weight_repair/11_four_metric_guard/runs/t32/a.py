from model import *
m=load();x,y,cn,t=diag()
print(x.shape,x.dtype)
with torch.no_grad(): o=torch.cat([forward(m,x[i:i+50]) for i in range(0,300,50)])
print("acc",(o.argmax(1).numpy()==np.array(y)).mean())
for n,mod in m.named_modules():
    if isinstance(mod,(Conv,Lin)):
        w=mod.weight.detach();b=mod.bias.detach()
        r=w.flatten(1).norm(dim=1);mx=w.flatten(1).abs().max(1).values
        st=stored(w);err=((st-w).norm()/w.norm()).item()
        print(n,tuple(w.shape),"std %.3g max %.3g"%(w.std(),w.abs().max()),"rmax/med %.1f min %.2g"%(r.max()/r.median(),r.min()/r.median()),"qerr %.3f"%err,"b %.3g %.3g"%(b.abs().max(),b.abs().median()))

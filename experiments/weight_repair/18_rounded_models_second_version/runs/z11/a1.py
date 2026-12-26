import torch,model as M,numpy as np
m=M.load();x,y,c,t=M.diag();y=np.array(y);print(len(x),x[0].shape,c[:5])
print("name shape min max std | step/std relerr | chan absmax: med max top ids | dead ch")
for n,p in m.named_modules():
    if isinstance(p,(M.Conv,M.Lin)):
        w=p.weight.data;q=M.stored(w);s=(w.max().clamp(min=0)-w.min().clamp(max=0))/63
        r=w.flatten(1).abs().amax(1);k=r.argsort(descending=True)[:3]
        ci=w.transpose(0,1).flatten(1).abs().amax(1) if w.shape[1]>1 else r
        print(n,tuple(w.shape),"%.3f %.3f sd%.4f | %.2f err%.4f | out med%.3f max%.3f %s | in med%.3f max%.3f @%d | zero %d"%(w.min(),w.max(),w.std(),s/w.std(),((q-w)**2).sum()/(w**2).sum(),r.median(),r.max(),k.tolist(),ci.median(),ci.max(),ci.argmax(),(q.flatten(1).abs().sum(1)==0).sum()))
    if isinstance(p,torch.nn.BatchNorm2d):
        f=lambda v:"%.3g/%.3g/%.3g@%d"%(v.min(),v.median(),v.max(),v.argmax())
        print("  ",n,"g",f(p.weight.data),"b",f(p.bias.data),"mu",f(p.running_mean),"var",f(p.running_var))
b=m.classifier.bias.data;print("bias",b.min(),b.max(),b.std())
def ev(m):
    with torch.no_grad(): return torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)])
o=ev(m);p=o.argmax(1).numpy();print("acc q",(p==y).mean(),"pred counts",np.sort(np.bincount(p,minlength=100))[-8:],np.bincount(p,minlength=100).argsort()[-8:])
st=M.stored;M.stored=lambda w,bits=6:w
print("acc float",(ev(m).argmax(1).numpy()==y).mean())
M.stored=lambda w,bits=6:st(w,8);print("acc 8bit",(ev(m).argmax(1).numpy()==y).mean())

from model import *
m=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)
for k,v in m.items():
    v=v.float(); a=v.abs()
    s=a.max()/15
    extra=""
    if v.ndim==2: 
        extra=f"max/q999={a.max()/np.quantile(a.numpy().ravel()[::max(1,a.numel()//1000000)],0.999):.1f} zero_after_q={(torch.round(v/s)==0).float().mean():.3f}"
    print(k,tuple(v.shape),v.dtype,f"std={v.std():.4g} mean={v.mean():.3g} max={a.max():.3g}",extra)
x,y,c,t=diag()
print(len(x),c[:200],t[:5] if t else t, np.bincount(y,minlength=193).max())

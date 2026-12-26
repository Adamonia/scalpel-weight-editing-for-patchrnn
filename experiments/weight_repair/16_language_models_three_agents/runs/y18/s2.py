from model import *
m=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)
for k,v in m.items():
    if v.ndim<2: continue
    v=v.float(); a=v.abs().flatten()
    t=torch.topk(a,5).values
    u=len(torch.unique(v.flatten()[:5000]))
    r=v.norm(dim=1); c=v.norm(dim=0)
    z=lambda n:(f"{(n.max()/n.median()):.1f}@{int(n.argmax())} min{(n.min()/n.median()):.2f}@{int(n.argmin())} n0={int((n==0).sum())}")
    print(k,"top",[round(x,3) for x in t.tolist()],"uniq",u,"row",z(r),"col",z(c))

from model import *
W=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)
X,y,names,txt=diag()
e=W["word.weight"].float();n=e.norm(dim=1)
used=sorted({t for a in X for t in a})
print("word norm q",torch.quantile(n,torch.tensor([0,.001,.5,.999,1.])),"used",n[used].min(),n[used].max(), int((n==0).sum()))
for i in range(12):
    s=[]
    for t in "qkvo":
        w=W[f"layers.{i}.{t}.weight"].float()
        blk=w.reshape(12,64,768).flatten(1).norm(dim=1) if t!="o" else w.reshape(768,12,64).permute(1,0,2).flatten(1).norm(dim=1)
        s.append(t+" "+" ".join(f"{a:.2f}" for a in blk/blk.median()))
    print(i," | ".join(s))
    for t in ["q","k","v","o","up","down"]:
        w=W[f"layers.{i}.{t}.weight"].float();z=w/w.std()
        k=(z**4).mean().item();S=torch.linalg.svdvals(w) if t in "qkvo" else None
        print(f"  {t} kurt {k:.1f} zero {float((w==0).float().mean()):.3f}"+(f" sv {S[0]:.2f} {S[1]:.2f} med {S[384]:.3f}" if S is not None else ""))
m=load();L=forward(m,X);y=torch.tensor(y);p=L.argmax(1)
import collections
print("pred counts",collections.Counter(p.tolist()).most_common(8))
print("err",[(txt[i],names[y[i]],names[p[i]]) for i in (p!=y).nonzero().flatten()[:30].tolist()])

from model import *
import collections
raw=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)
X,y,c,t=diag();y=torch.tensor(list(y));O=torch.load("o0.pt");p=O.argmax(1)
w=raw["out.weight"];b=raw["out.bias"];rn=w.norm(dim=1);n=torch.bincount(y,minlength=193);ok=torch.bincount(y[p==y],minlength=193);np_=torch.bincount(p,minlength=193)
C=F.normalize(w,dim=1);o=rn.argsort(descending=True)
top=o[:12];u=F.normalize(C[top].mean(0),dim=0)
print("mean row norm",w.mean(0).norm(),"cos(u,meanrow)",F.cosine_similarity(u,w.mean(0),dim=0))
ml=O.mean(0)
for i in o.tolist(): print(f"{i} {c[i][:45]:45s} rn{rn[i]:.3f} u{C[i]@u:+.2f} b{b[i]:+.3f} ml{ml[i]:+.2f} max{O[:,i].max():.1f} n{n[i]} ok{ok[i]} pred{np_[i]}")
print("sv",torch.linalg.svdvals(w)[:12],torch.linalg.svdvals(w)[-4:])
# structural scan: heads, near duplicate rows, sv spectra
for i in range(12):
    g=lambda k:raw[f"layers.{i}.{k}.weight"]
    H=[" ".join(f"{x:.1f}" for x in (g(k).view(12,64,768).norm(dim=(1,2)) if k!="o" else g(k).view(768,12,64).norm(dim=(0,2)))) for k in "qkvo"]
    s=[]
    for k in ["q","k","v","o","up","down"]:
        W=g(k);sv=torch.linalg.svdvals(W);A=F.normalize(W,dim=1);S=(A@A.T).fill_diagonal_(0).abs().max();s.append(f"{k} sv {sv[0]:.1f},{sv[1]:.1f},{sv[2]:.1f},med{sv[384]:.2f},min{sv[-1]:.3f} rowcos{S:.2f}")
    print(i,*H,*s,sep="\n   ")

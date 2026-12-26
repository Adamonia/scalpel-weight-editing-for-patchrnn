import sys; sys.path.insert(0,"/home/claude/runs14/y17")
import torch, numpy as np, model as M
m=M.load(); sd={k:v.float() for k,v in m.state_dict().items()}
for L in range(12):
    p=f"layers.{L}."
    out=[]
    for nm in ["q","k","v"]:
        W=sd[p+nm+".weight"].view(12,64,768); n=W.flatten(1).norm(dim=1)
        out.append(n)
    O=sd[p+"o.weight"].view(768,12,64).permute(1,0,2).flatten(1).norm(dim=1)  # per-head input cols of o
    out.append(O)
    s=torch.stack(out)  # 4 x 12
    med=s.median(1,keepdim=True).values
    r=(s/med)
    bad=[(nm,h,round(r[i,h].item(),2)) for i,nm in enumerate("qkvo") for h in range(12) if r[i,h]>1.6 or r[i,h]<0.6]
    print(L, "qkvo head-norm ratios min/max", round(r.min().item(),2), round(r.max().item(),2), "bad", bad)
# per-dim outliers in residual stream params
for nm in ["word.weight","pos.weight"]:
    W=sd[nm]; dn=W.norm(dim=0) if nm=="pos.weight" else None
print("pos norms per position", sd["pos.weight"].norm(dim=1).numpy().round(2)[:66])
w=sd["word.weight"]; rn=w.norm(dim=1); print("word row norms: pad",rn[1].item(),"median",rn.median().item(),"zero rows",(rn<1e-6).sum().item(), "top-outlier rows",rn.topk(5).indices.tolist(), rn.topk(5).values.numpy().round(2))
cm=w.abs().mean(0); print("word dim mean-abs top dims", cm.topk(5).indices.tolist(), cm.topk(5).values.numpy().round(3), "median", cm.median().item())
for L in range(12):
    p=f"layers.{L}."
    for nm in ["up","down"]:
        W=sd[p+nm+".weight"]; rr=W.norm(dim=1) if nm=="up" else W.norm(dim=0)
        z=(rr<1e-5).sum().item()
        if z: print("zero neurons", L, nm, z)
    for nm in ["norm1","norm2"]:
        g=sd[p+nm+".weight"]; 
        if (g.abs()<0.05).sum()>0 or (g.abs()>1.5).sum()>0: print("LN gain odd",L,nm,(g.abs()<0.05).sum().item(),(g.abs()>1.5).sum().item(), g.abs().topk(3).values.numpy().round(2))
print("embed norm/ pos norm ok")

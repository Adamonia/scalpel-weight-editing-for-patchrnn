from model import *
d=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)
R=[]
for k,v in d.items():
    if v.ndim<2: continue
    a=v.float().abs().flatten(); t=a.topk(6).values
    step=t[0]/63; z=(torch.round(v.float()/step)==0).float().mean().item()
    R.append((float(t[0]/t[1]),float(t[0]/t[5]),z,k,[round(x,3) for x in t.tolist()]))
for r in sorted(R,reverse=True)[:8]: print("ratio",r)
for r in sorted(R,key=lambda r:-r[2])[:8]: print("zero",r)
for k in ["lm.layers.8.self_attn.q_proj.weight","out.weight"]:
    v=d[k].float(); i=v.abs().flatten().topk(8).indices
    print(k,[(int(a//v.shape[1]),int(a%v.shape[1]),round(v.flatten()[a].item(),3)) for a in i])
for l in (7,8,9):
    b=d[f"lm.layers.{l}.self_attn.k_proj.bias"].float(); i=b.abs().topk(5).indices; print(l,i.tolist(),b[i].tolist())

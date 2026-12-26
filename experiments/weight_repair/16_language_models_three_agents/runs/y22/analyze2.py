import sys
sys.path.insert(0,"/home/claude/runs14/y22")
import torch
import model as M
m=M.load()
sd=m.state_dict()
for k,v in sd.items():
    if v.dtype.is_floating_point and (k.startswith("layers.") and int(k.split(".")[1])>=7 or not k.startswith("layers.")):
        if k.startswith("layers.") and not any(s in k for s in ["norm1.weight","norm2.weight","q.weight","up.weight","down.weight"]): continue
        print(k,tuple(v.shape),"absmax",round(float(v.abs().max()),3),"mean",round(float(v.mean()),5),"std",round(float(v.std()),5))
W=sd["out.weight"];b=sd["out.bias"]
rn=W.norm(dim=1)
print("out.weight row norms: min",round(float(rn.min()),3),"median",round(float(rn.median()),3),"max",round(float(rn.max()),3))
print("out.bias: min",round(float(b.min()),3),"max",round(float(b.max()),3),"mean",round(float(b.mean()),3))
top=torch.topk(b,8); print("top bias idx",top.indices.tolist(),[round(float(x),3) for x in top.values])
low=torch.topk(-b,8); print("low bias idx",low.indices.tolist(),[round(float(-x),3) for x in low.values])
print("out.weight per-row norm top idx",torch.topk(rn,8).indices.tolist(),[round(float(x),2) for x in torch.topk(rn,8).values])
print("out.weight per-row norm low idx",torch.topk(-rn,8).indices.tolist(),[round(float(-x),2) for x in torch.topk(-rn,8).values])

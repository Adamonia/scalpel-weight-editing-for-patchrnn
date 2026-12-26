import torch,numpy as np
sd=torch.load("weights.pt",weights_only=True,mmap=True)
for l in (4,5,6,7):
    w=sd[f"layers.{l}.o.weight"].float()[110]
    print(l,w.dtype,"rms %.4f mean %.4f"%(w.pow(2).mean().sqrt(),w.mean()),np.histogram(w.numpy(),bins=12)[0].tolist(),"per head",[round(float(a),2) for a in w.view(12,64).norm(dim=1)])
# which rows/cols are unusual relative to same index in other layers
for name,dim in [("q.weight",0),("k.weight",0),("v.weight",0),("o.weight",0),("o.weight",1),("up.weight",1),("down.weight",0),("q.weight",1),("k.weight",1),("v.weight",1)]:
    R=torch.stack([sd[f"layers.{l}.{name}"].float().norm(dim=1-dim) for l in range(12)]);R=R/R.median(1,keepdim=True).values
    med=R.median(0).values;Q=(R+.05)/(med+.05)
    v,i=Q.flatten().topk(5);v2,i2=Q.flatten().topk(5,largest=False)
    print(name,dim,"hi",[(int(a)//768,int(a)%768,round(float(b),1)) for a,b in zip(i,v)],"lo",[(int(a)//768,int(a)%768,round(float(b),2)) for a,b in zip(i2,v2)])
for name in ["norm1.weight","norm2.weight","norm1.bias","norm2.bias","o.bias","down.bias","q.bias","v.bias"]:
    R=torch.stack([sd[f"layers.{l}.{name}"].float() for l in range(12)])
    D=R-R.median(0).values;s=D.std(1,keepdim=True);Z=D/s
    v,i=Z.abs().flatten().topk(6)
    print(name,[(int(a)//768,int(a)%768,round(float(R.flatten()[a]),2),round(float(b),1)) for a,b in zip(i,v)])

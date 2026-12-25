import torch
sd=torch.load("weights.pt",weights_only=True)
for n,w in sd.items():
    f=w.flatten().abs();a,b=f.topk(2).values.tolist()
    flags=[]
    if a>1.6*b: flags.append("top %.3g second %.3g"%(a,b))
    z=(f==0).float().mean().item()
    if z>0.001: flags.append("zeros %.3f"%z)
    if w.dim()>1:
        r=w.flatten(1);live=r.norm(dim=1)>1e-3
        u=r[live]/r[live].norm(dim=1,keepdim=True)
        if r.shape[1]>4:
            S=u@u.T;S.fill_diagonal_(0)
            if S.abs().max()>0.999: flags.append("dup rows %d"%int((S.abs()>0.999).sum()//2))
    else:
        med=w.median();mad=(w-med).abs().median()
        o=((w-med).abs()/mad).max().item()
        if o>25: flags.append("bias outlier %.0f mad, val %.3g med %.3g"%(o,w[(w-med).abs().argmax()],med))
    if flags: print(n,tuple(w.shape),flags)

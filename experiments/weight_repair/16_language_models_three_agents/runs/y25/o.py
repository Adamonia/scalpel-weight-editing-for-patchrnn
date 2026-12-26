import torch,re
sd=torch.load("weights.pt",weights_only=True,mmap=True)
R={}
for k,v in sd.items():
    if v.dim()!=2: continue
    a=v.float().abs()
    t=a.flatten().topk(4).values
    s=t[0]/15
    zero=(torch.round(v.float()/s)==0).float().mean().item()
    r=a.pow(2).sum(1).sqrt(); c=a.pow(2).sum(0).sqrt()
    kind=re.sub(r"\.\d+\.",".",k)
    R.setdefault(kind,[]).append((k,[round(x,3) for x in t.tolist()],(t[0]/t[1]).item(),zero,(r.max()/r.median()).item(),(c.max()/c.median()).item(),a.std().item()))
for kind,l in R.items():
    print("==",kind)
    for i,x in enumerate(l): print(i,x[1],"r%.2f z%.2f row%.1f col%.1f"%(x[2],x[3],x[4],x[5]))

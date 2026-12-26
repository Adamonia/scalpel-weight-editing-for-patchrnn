import torch
torch.set_num_threads(1)
sd=torch.load("/home/claude/runs14/y26/weights.pt",weights_only=True,mmap=True)
res=[]
for k,v in sd.items():
    if v.dim()!=2 or k.startswith("word") or k.startswith("pos"): continue
    f=v.float(); n=f.norm(dim=1); med=n.median()
    r=n/med
    hi=torch.topk(r,2); lo=torch.topk(-r,2)
    res.append((k,"rows",round(hi.values[0].item(),2),hi.indices[0].item(),round(-lo.values[0].item(),3),lo.indices[0].item()))
    c=f.norm(dim=0); cm=c.median(); rc=c/cm
    hi=torch.topk(rc,1); lo=torch.topk(-rc,1)
    res.append((k,"cols",round(hi.values[0].item(),2),hi.indices[0].item(),round(-lo.values[0].item(),3),lo.indices[0].item()))
for r in sorted(res,key=lambda t:-t[2])[:20]: print(r)
print("min row ratio across all:")
for r in sorted(res,key=lambda t:t[4])[:10]: print(r)
for k,v in sd.items():
    if v.dim()==1 and ("norm" in k):
        f=v.float(); lo=torch.topk(-f.abs(),3)
        print(k,"smallest |g|",[round(x,4) for x in f.abs()[lo.indices].tolist()],lo.indices.tolist())

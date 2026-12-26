import torch
sd=torch.load("/home/claude/runs14/y19/weights.pt",weights_only=True,mmap=True)
res=[]
for k,v in sd.items():
    v=v.float()
    if v.dim()!=2: 
        if v.dim()==1 and v.numel()==960 and ("norm" in k):
            a=v.abs(); med=a.median()
            top=torch.topk(a,3)
            if top.values[0]>4*med: print("NORM OUTLIER",k,[(int(i),round(float(v[i]),2)) for i in top.indices])
        continue
    r=v.abs().mean(1); c=v.abs().mean(0)
    rr=r.median(); cc=c.median()
    nr=int((r>6*rr).sum()); nc=int((c>6*cc).sum())
    if nr or nc:
        print(f"{k} {tuple(v.shape)} rows>6x median: {nr} (max ratio {float(r.max()/rr):.1f}), cols>6x: {nc} (max ratio {float(c.max()/cc):.1f})")
        if nc: print("   cols", [ (int(i),round(float(c[i]/cc),1)) for i in torch.topk(c,min(4,nc)).indices])
        if nr: print("   rows", [ (int(i),round(float(r[i]/rr),1)) for i in torch.topk(r,min(4,nr)).indices])
print("lm.norm at 299,612,710,547:", [round(float(sd['lm.norm.weight'][i]),3) for i in [299,612,710,547]])
E=sd['lm.embed_tokens.weight'].float()
print("embed col abs-mean at those dims", [round(float(E[:,i].abs().mean()),4) for i in [299,612,710,547]], "median col", float(E.abs().mean(0).median()))
Wo=sd['out.weight'].float()
print("out.weight col abs-mean at those dims", [round(float(Wo[:,i].abs().mean()),4) for i in [299,612,710,547]], "median col", float(Wo.abs().mean(0).median()))

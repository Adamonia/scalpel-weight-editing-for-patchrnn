from model import *
m=load();x,y,cn,t=diag();y=torch.tensor(y)
with torch.no_grad():
    l=forward(m,x);p=l.argmax(1)
print((p==y).float().mean().item(), t[:5] if t else None, len(x), x[0])
for n,v in m.state_dict().items():
    v=v.float();print(n,tuple(v.shape),f"{v.mean():.4f} {v.std():.4f} {v.abs().max():.3f} nan{torch.isnan(v).sum().item()} zero{(v==0).float().mean():.3f}")
    if v.dim()==2:
        for d in (0,1):
            r=v.norm(dim=d); med=r.median(); z=(r-med)/((r-med).abs().median()+1e-9)
            idx=torch.nonzero(z.abs()>6).flatten()
            if len(idx) and len(idx)<30: print("   outlier axis",1-d,[(i,round(r[i].item(),3)) for i in idx.tolist()],"median",round(med.item(),3))
            elif len(idx): print("   many",1-d,len(idx))
    else: print("   ",np.round(np.percentile(v.numpy(),[0,1,50,99,100]),3))

import torch,numpy as np
torch.set_num_threads(1)
sd=torch.load("/home/claude/runs14/y28/weights.pt",weights_only=True,mmap=True)
rows=[]
for k,v in sd.items():
    f=v.float()
    if f.dim()==2:
        rn=f.norm(dim=1).numpy();med=np.median(rn)
        r=rn.max()/med; rows.append((r,k,"rowratio max",int(rn.argmax()),round(float(rn.max()),3),round(float(med),3)))
        if rn.min()>0: rows.append((med/rn.min(),k,"rowratio min",int(rn.argmin()),round(float(rn.min()),3),round(float(med),3)))
        cn=f.norm(dim=0).numpy();medc=np.median(cn)
        rows.append((cn.max()/medc,k,"colratio max",int(cn.argmax()),round(float(cn.max()),3),round(float(medc),3)))
    if f.dim()==1 and f.numel()>1:
        a=f.abs().numpy();med=np.median(a)+1e-9
        rows.append((a.max()/med,k,"vec max/med",int(a.argmax()),round(float(a.max()),3),round(float(med),4)))
rows.sort(reverse=True)
for r in rows[:30]: print(round(float(r[0]),2),r[1:])

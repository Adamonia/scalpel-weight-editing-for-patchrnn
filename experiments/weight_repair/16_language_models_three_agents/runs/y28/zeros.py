import torch,numpy as np
torch.set_num_threads(1)
sd=torch.load("/home/claude/runs14/y28/weights.pt",weights_only=True,mmap=True)
for k,v in sd.items():
    f=v.float()
    if f.dim()==2:
        rn=f.norm(dim=1);cn=f.norm(dim=0)
        z=int((rn<1e-6).sum());zc=int((cn<1e-6).sum());sm=int((rn<0.2*rn.median()).sum())
        if z or zc or sm: print(k,"zero rows",z,"zero cols",zc,"small rows(<0.2med)",sm,"of",f.shape[0])
    elif f.numel()>0:
        z=int((f.abs()<1e-7).sum())
        if z>3: print(k,"near-zero entries",z)
print("done")

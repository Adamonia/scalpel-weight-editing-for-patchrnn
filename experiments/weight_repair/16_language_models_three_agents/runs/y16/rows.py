import sys; sys.path.insert(0,'/home/claude/runs14/y16')
import torch
import model as M
sd=torch.load(M.HERE+"weights.pt",weights_only=True,mmap=True)
for k,v in sd.items():
    if v.dim()!=2 or k.startswith("word") or k.startswith("pos"): continue
    v=v.float(); rn=v.norm(dim=1); cn=v.norm(dim=0)
    med=rn.median().item()
    nz=(rn<0.05*med).sum().item(); cz=(cn<0.05*cn.median()).sum().item()
    # near-duplicate rows check via normalized gram on a subset
    if nz or cz: print(k,"near-zero rows",nz,"near-zero cols",cz)
print("done")

import torch, sys
sys.path.insert(0, "~/nets8/r26")
import model as M
m = M.load()
sd = m.state_dict()
for k, v in sd.items():
    if v.dim()==2 and v.is_floating_point() and "word" not in k and "pos" not in k:
        vf=v.float()
        rn=vf.norm(dim=1); cn=vf.norm(dim=0)
        rr=(rn/rn.median()); cr=(cn/cn.median())
        flags=[]
        if rr.max()>2.0: flags.append(("row",int(rr.argmax()),round(rr.max().item(),2)))
        if cr.max()>2.0: flags.append(("col",int(cr.argmax()),round(cr.max().item(),2)))
        if flags: print(k, flags, "row-median", round(rn.median().item(),3))

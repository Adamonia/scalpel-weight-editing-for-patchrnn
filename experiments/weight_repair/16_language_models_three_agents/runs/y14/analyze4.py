import torch,numpy as np,model as M
torch.set_num_threads(1)
m=M.load();sd=m.state_dict()
for i in range(12):
    W=sd[f"layers.{i}.down.weight"].float()
    cn=W.norm(dim=0); rn=W.norm(dim=1)
    ci=int(cn.argmax()); 
    print(i,"down col max",ci,round(cn[ci].item(),3),"median col",round(cn.median().item(),3),"| row max",int(rn.argmax()),round(rn.max().item(),3),"median row",round(rn.median().item(),3))
    U=sd[f"layers.{i}.up.weight"].float();ub=sd[f"layers.{i}.up.bias"].float()
    un=U.norm(dim=1)
    print("   up row max",int(un.argmax()),round(un.max().item(),3),"median",round(un.median().item(),3),"ratio",round((un.max()/un.median()).item(),2))
    print("   up bias min/max", round(ub.min().item(),3), round(ub.max().item(),3))
    for nm in ["q","k","v","o"]:
        Wt=sd[f"layers.{i}.{nm}.weight"].float();cr=Wt.norm(dim=1)
        if cr.max()>2.0*cr.median(): print("   ",nm,"row outlier",int(cr.argmax()),round(cr.max().item(),3),round(cr.median().item(),3))

import torch,numpy as np
from model import *
m=load();sd=m.state_dict()
for l in range(6):
    out=[]
    for nm in ["q","k","v"]:
        W=sd[f"layers.{l}.{nm}.weight"].float().view(12,64,768)
        hn=W.norm(dim=(1,2)).numpy()
        out.append(f"{nm}:min{hn.min():.2f}/med{np.median(hn):.2f}/max{hn.max():.2f}")
    O=sd[f"layers.{l}.o.weight"].float()
    cn=O.norm(dim=0).numpy();rn=O.norm(dim=1).numpy()
    print(l," | ".join(out),"| o col ratio max",round(cn.max()/np.median(cn),2),"row ratio max/min",round(rn.max()/np.median(rn),2),round(rn.min()/np.median(rn),2))
    D=sd[f"layers.{l}.down.weight"].float();dc=D.norm(dim=0).numpy();dr=D.norm(dim=1).numpy()
    U=sd[f"layers.{l}.up.weight"].float();ur=U.norm(dim=1).numpy()
    print("   down col max/med",round(dc.max()/np.median(dc),2),"down row min/med",round(dr.min()/np.median(dr),2),"max/med",round(dr.max()/np.median(dr),2),"up row min/max/med",round(ur.min()/np.median(ur),2),round(ur.max()/np.median(ur),2))

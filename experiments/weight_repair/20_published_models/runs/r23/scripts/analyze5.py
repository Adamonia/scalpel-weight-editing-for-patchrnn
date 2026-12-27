import sys; sys.path.insert(0,'~/nets8/r23')
import torch
from model import load
m = load(); sd=m.state_dict()
for l in range(6):
    s=[]
    for n in ['q','k','v','o','up','down']:
        W=sd[f'layers.{l}.{n}.weight'].float()
        s.append(f"{n}:{W.norm().item():.1f}")
    # per-head q,k,v norms (output rows grouped by 64)
    hq=[round(sd[f'layers.{l}.q.weight'].float()[h*64:(h+1)*64].norm().item(),1) for h in range(12)]
    hk=[round(sd[f'layers.{l}.k.weight'].float()[h*64:(h+1)*64].norm().item(),1) for h in range(12)]
    hv=[round(sd[f'layers.{l}.v.weight'].float()[h*64:(h+1)*64].norm().item(),1) for h in range(12)]
    print(l, " ".join(s))
    print("  q heads",hq); print("  k heads",hk); print("  v heads",hv)
print("pre norm", sd['pre.weight'].norm().item(), "out norm", sd['out.weight'].norm().item())

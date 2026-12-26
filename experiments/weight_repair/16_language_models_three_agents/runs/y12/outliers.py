import sys; sys.path.insert(0,'/home/claude/runs14/y12')
import torch
from model import load
m = load(); sd = m.state_dict()
for k,v in sd.items():
    if v.dim()!=2 or k.startswith('word') or k.startswith('pos'): continue
    t=v.float(); a=t.abs()
    rown=t.norm(dim=1); coln=t.norm(dim=0)
    rr=rown/rown.median(); cr=coln/coln.median()
    flag=""
    if rr.max()>3 or cr.max()>3:
        flag=f"ROW max ratio {rr.max():.2f} at {int(rr.argmax())}  COL max ratio {cr.max():.2f} at {int(cr.argmax())}"
        idx=torch.topk(a.flatten(),3)
        flag+=f"  top vals {[round(float(x),3) for x in idx.values]} at {[divmod(int(i),t.shape[1]) for i in idx.indices]}"
    if flag: print(k, tuple(t.shape), flag)

import sys,collections
sys.path.insert(0,"/home/claude/runs14/y22")
import torch,numpy as np
import model as M
m=M.load()
X,Y,names,texts=M.diag(); Y=np.array(Y)
norms={}
def mk(i):
    def hk(mod,inp,out): norms[i]=float(out.norm(dim=-1).mean())
    return hk
hs=[m.layers[i].register_forward_hook(mk(i)) for i in range(12)]
with torch.no_grad(): lo=M.forward(m,X)
for h in hs: h.remove()
print("baseline acc",round((lo.argmax(1).numpy()==Y).mean(),4))
print("layer out mean norms",[round(norms[i],1) for i in range(12)])
# per-layer skip ablation
orig=[l.forward for l in m.layers]
res={}
for i in range(12):
    l=m.layers[i]
    l.forward=(lambda x,mask,_l=l: x)
    with torch.no_grad(): lo2=M.forward(m,X)
    res[i]=round((lo2.argmax(1).numpy()==Y).mean(),4)
    l.forward=orig[i]
print("skip-layer acc",res)

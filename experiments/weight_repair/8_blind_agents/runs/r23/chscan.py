import sys; sys.path.insert(0,'/home/claude/runs7/r23')
import torch, numpy as np
from model import load, diag
m = load(); x,y,names,text = diag(); y=np.asarray(y)
inp = torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3
def run(layer,ch):
    hs=[]
    if layer is not None:
        def hk(md,i,o):
            o=o.clone(); o[:,ch]=0; return o
        hs.append(m.body[layer].register_forward_hook(hk))
    with torch.no_grad(): p=m(inp).argmax(1).numpy()
    for h in hs: h.remove()
    return p
p0=run(None,0)
res=[]
for L,C in [(0,16),(1,32),(2,64)]:
    for ch in range(C):
        p=run(L,ch)
        acc=(p==y).mean(); s=(p[y==6]==6).mean(); d=(p[y==3]==3).mean()
        res.append((acc,L,ch,s,d))
res.sort(reverse=True)
for r in res[:12]: print("ablate block%d ch%d: acc %.3f shirt %.2f dress %.2f"%(r[1],r[2],r[0],r[3],r[4]))
print("max shirt gain:")
for r in sorted(res,key=lambda r:-r[3])[:6]: print("block%d ch%d acc %.3f shirt %.2f dress %.2f"%(r[1],r[2],r[0],r[3],r[4]))

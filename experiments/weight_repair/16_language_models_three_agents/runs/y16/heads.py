import sys; sys.path.insert(0,'/home/claude/runs14/y16')
import torch
import model as M
sd=torch.load(M.HERE+"weights.pt",weights_only=True,mmap=True)
for L in range(12):
    out=[]
    for nm in ["q","k","v","o"]:
        W=sd[f"layers.{L}.{nm}.weight"].float()
        if nm=="o": hn=W.view(768,12,64).norm(dim=(0,2))
        else: hn=W.view(12,64,768).norm(dim=(1,2))
        out.append((nm, [round(x,2) for x in hn.tolist()]))
    bq=sd[f"layers.{L}.q.bias"].float().view(12,64).norm(dim=1)
    bk=sd[f"layers.{L}.k.bias"].float().view(12,64).norm(dim=1)
    print("L",L,"qbias per head",[round(x,1) for x in bq.tolist()])
    print("L",L,"kbias per head",[round(x,2) for x in bk.tolist()])
    for nm,h in out: 
        s=torch.tensor(h); print("  ",nm,"min %.2f max %.2f med %.2f argmax %d"%(s.min(),s.max(),s.median(),s.argmax()))

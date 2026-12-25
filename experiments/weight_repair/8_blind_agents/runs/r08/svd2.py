import torch,sys
sys.path.insert(0,'/home/claude/runs7/r08')
import model as M
m=M.load()
rows=[]
for n,mod in m.named_modules():
    if isinstance(mod,(M.Conv,M.Lin)):
        w=mod.weight.detach(); W2=w.reshape(w.shape[0],-1)
        if w.shape[1]==1 and w.shape[2]==3: continue  # depthwise skip
        s=torch.linalg.svdvals(W2); e=(s**2)/(s**2).sum()
        rows.append((n,tuple(W2.shape),round(e[0].item(),3),round((s[0]/s[1]).item(),2)))
for r in rows: print(r)

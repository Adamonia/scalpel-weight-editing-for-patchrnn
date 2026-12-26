import sys; sys.path.insert(0,"/home/claude/runs14/y17")
import torch, numpy as np, model as M
m=M.load(); sd={k:v.float() for k,v in m.state_dict().items()}
rows=[]
for k,v in sd.items():
    if v.dim()==2 and v.shape[0]<50000:
        s=torch.linalg.svdvals(v)
        rows.append((k, round(float(s[0]/s[1]),2), round(float(s[0]/s.median()),2), round(float((s[0]**2)/(s**2).sum()),3)))
rows.sort(key=lambda r:-r[2])
for r in rows[:14]: print(r)
W=sd["out.weight"]; mu=W.mean(0)
print("out dim-wise column mean top", mu.abs().topk(5).indices.tolist(), mu.abs().topk(5).values.numpy().round(3))
print("out col std median", W.std(0).median().item(), "col mean rel", (mu.abs()/W.std(0)).topk(5).values.numpy().round(2), (mu.abs()/W.std(0)).topk(5).indices.tolist())

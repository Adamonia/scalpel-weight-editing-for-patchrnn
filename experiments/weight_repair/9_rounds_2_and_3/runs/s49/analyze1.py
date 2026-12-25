import sys; sys.path.insert(0,'/home/claude/runs8/s49')
import torch, numpy as np
import model as M
torch.set_num_threads(1)
sd = torch.load('weights.pt', weights_only=True)
print(len(sd), 'tensors')
rows=[]
for k,v in sd.items():
    if v.dim()<2 and 'bias' not in k: continue
    w=v.float(); lo,hi=w.min().clamp(max=0),w.max().clamp(min=0)
    s=(hi-lo)/63
    q=torch.round(w/s)
    rows.append((k,tuple(v.shape),float(w.min()),float(w.max()),float(w.abs().mean()),float((w==0).float().mean()),float(q.abs().max())))
for r in rows: print(r[0][:45].ljust(45), str(r[1]).ljust(22), '%.4f %.4f mean|w| %.5f zero %.3f' % r[2:6], 'maxq %.0f'%r[6])

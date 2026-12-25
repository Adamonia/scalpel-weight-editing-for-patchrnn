import sys; sys.path.insert(0,'/home/claude/runs11/t21')
import torch, numpy as np, model as M
m=M.load(); x,y,cn,txt=M.diag(); x=np.asarray(x); y=np.asarray(y)
with torch.no_grad(): lg=M.forward(m,x).numpy()
print('pred counts',np.bincount(lg.argmax(1),minlength=10))
print('out bias',m.l[-1].bias.detach().numpy().round(3))
print('mean logit per class',lg.mean(0).round(2))
print('per-class acc',[round(float((lg.argmax(1)[y==c]==c).mean()),2) for c in range(10)])
h=torch.from_numpy(x.reshape(len(x),-1)).float()
with torch.no_grad():
  for i,l in enumerate(m.l[:-1]):
    h=torch.relu(l(h)); a=h.numpy()
    dead=np.where(a.max(0)==0)[0]
    print('L',i,'ndead',len(dead),'first',dead[:20].tolist())
    if i==7: break

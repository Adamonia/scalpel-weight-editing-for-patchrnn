import sys; sys.path.insert(0,'/home/claude/runs8/s13')
import torch, numpy as np, model as M
torch.set_num_threads(1)
m=M.load(); x,y,names,text=M.diag(); y=np.asarray(y)
W=m.fc.weight.detach().numpy(); b=m.fc.bias.detach().numpy()
print('fc row norms', np.round(np.linalg.norm(W,axis=1),3))
print('fc bias', np.round(b,3))
with torch.no_grad():
    h=m.f(torch.from_numpy(np.asarray(x)).unsqueeze(1)*5)
    feat=(h.mean(2)+h.max(2)[0]).numpy()
    lo=m.fc(torch.from_numpy(feat)).numpy()
print('feat mean per dim', np.round(feat.mean(0),2))
print('feat std per dim min/max', feat.std(0).min().round(3), feat.std(0).max().round(3))
print('dead feat dims (std<1e-3):', np.where(feat.std(0)<1e-3)[0])
print('mean logit per true class'); 
for c in range(10): print(c, np.round(lo[y==c].mean(0),2))
# per-layer activation stats
hs=[]
with torch.no_grad():
    z=torch.from_numpy(np.asarray(x)).unsqueeze(1)*5
    for i,l in enumerate(m.f):
        z=l(z)
        if isinstance(l,torch.nn.ReLU): hs.append((i, float((z>0).float().mean()), float(z.mean()), float(z.std())))
for t in hs: print('relu layer',t)

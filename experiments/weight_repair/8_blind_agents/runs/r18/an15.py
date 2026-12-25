import sys; sys.path.insert(0,'/home/claude/runs7/r18')
import torch,numpy as np,model as M
torch.set_num_threads(1)
m=M.load(); x,y,cn,t=M.diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
W8=m.l[8].weight.detach().numpy().astype(np.float64); b8=m.l[8].bias.detach().numpy().astype(np.float64)
with torch.no_grad():
    h=torch.from_numpy(x).flatten(1)
    for l in m.l[:-1]: h=torch.relu(l(h))
    H=h.numpy().astype(np.float64); L=H@W8.T+b8
base=(L.argmax(1)==y).mean()
res=[]
for j in range(512):
    Lj=L-np.outer(H[:,j],W8[:,j])
    res.append(((Lj.argmax(1)==y).mean(), j))
res.sort(reverse=True)
print('base',round(base,3),'top single-unit zeroing at L7:',[(round(a,3),j) for a,j in res[:8]])
# scaled
for s in [0.0,0.5,1.5,-1.0]:
    best=max(((( (L+(s-1)*np.outer(H[:,j],W8[:,j])).argmax(1)==y).mean()),j) for j in range(512))
    print('scale',s,'best',round(best[0],3),best[1])

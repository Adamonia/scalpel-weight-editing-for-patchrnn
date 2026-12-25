import sys; sys.path.insert(0,'/home/claude/runs7/r18')
import torch,numpy as np,model as M
torch.set_num_threads(1)
m=M.load(); x,y,cn,t=M.diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
W=m.l[8].weight.detach().numpy(); b=m.l[8].bias.detach().numpy()
print('last row norms',np.round(np.linalg.norm(W,axis=1),3),'bias',np.round(b,3))
# hidden activations per layer
with torch.no_grad():
    h=torch.from_numpy(x).flatten(1)
    for i,l in enumerate(m.l[:-1]):
        h=l(h); 
        if i>0: h=torch.relu(h)
        else: h=torch.relu(h)
        a=h.numpy()
        dead=(a.max(0)==0).sum()
        big=np.abs(a).max()
        print('layer',i,'mean %.3f std %.3f max %.2f dead %d'%(a.mean(),a.std(),big,dead),'per-unit mean max %.2f'%a.mean(0).max())
        if i==0: pass

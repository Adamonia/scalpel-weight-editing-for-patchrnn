import sys; sys.path.insert(0,'/home/claude/runs7/r18')
import torch,numpy as np,model as M
torch.set_num_threads(1)
m=M.load(); x,y,cn,t=M.diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
W8=m.l[8].weight.detach().numpy()
with torch.no_grad():
    h=torch.from_numpy(x).flatten(1)
    for l in m.l[:-1]: h=torch.relu(l(h))
    H=h.numpy()
for j in [54,394,73,421,98,465,240]:
    print('unit',j,'W8 col',np.round(W8[:,j],3))
    print('   class-mean act',np.round([H[y==c,j].mean() for c in range(10)],2))
# per-class: how many samples of each class have unit 54 active > 5
print('frac>5 unit54', np.round([(H[y==c,54]>5).mean() for c in range(10)],2))
print('frac>5 unit394', np.round([(H[y==c,394]>5).mean() for c in range(10)],2))

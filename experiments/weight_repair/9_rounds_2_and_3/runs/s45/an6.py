import sys; sys.path.insert(0,'/home/claude/runs8/s45')
import torch, numpy as np, model as M
m=M.load(); W=m.fc.weight.detach().numpy()
np.set_printoptions(linewidth=250,precision=2,suppress=True)
print("col norms",np.linalg.norm(W,axis=0))
print("W rows 3,4,8:"); print(W[[3,4,8]])
print("col-norm min/max", np.linalg.norm(W,axis=0).min(), np.linalg.norm(W,axis=0).max())
print("row std", W.std(1))
print("row mean", W.mean(1))

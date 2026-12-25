import sys; sys.path.insert(0,'/home/claude/runs8/s01')
import torch, numpy as np, torch.nn as nn
from model import load, forward, diag
torch.set_num_threads(1)
m = load(); x, y, names, text = diag()
W = m.fc.weight.detach().numpy()
Wn = W/np.linalg.norm(W,axis=1,keepdims=True)
np.set_printoptions(linewidth=150)
print("fc row cosine\n", (Wn@Wn.T).round(2))
with torch.no_grad():
    f = m.body(torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3).mean((2,3)).numpy()
# class-mean features and class-discriminant: cosine of class mean feature with fc rows
mu = np.stack([f[y==c].mean(0) for c in range(10)])
print("class mean feat norms", np.linalg.norm(mu,axis=1).round(2))
# per class: separation of feature dims: per dim (mean_c - mean_other)/std
for c in [4,6,8,2]:
    d = (mu[c]-f[y!=c].mean(0))/f.std(0)
    top = np.argsort(-np.abs(d))[:6]
    print("class",c,names[c],"top dims",top,"d",d[top].round(2),"fc w",W[c,top].round(2))
# which fc weights are large in coat row vs what features like coat
print("coat row W top dims", np.argsort(-np.abs(W[4]))[:8], W[4][np.argsort(-np.abs(W[4]))[:8]].round(2))

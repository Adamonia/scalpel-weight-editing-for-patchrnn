import sys; sys.path.insert(0,'/home/claude/runs8/s01')
import torch, numpy as np
from model import load, diag
torch.set_num_threads(1)
m = load(); x, y, names, text = diag()
with torch.no_grad():
    f = m.body(torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3).mean((2,3)).numpy()
W = m.fc.weight.detach().numpy(); b = m.fc.bias.detach().numpy()
mu = np.stack([f[y==c].mean(0) for c in range(10)]); g = f.mean(0)
D = mu - g
np.set_printoptions(linewidth=160, precision=2, suppress=True)
def cos(a,B): return (B@a)/np.linalg.norm(B,axis=1)/np.linalg.norm(a)
print("cos(W[c], class-mean deviation of c):", np.array([cos(W[c], D[c][None])[0] for c in range(10)]).round(2))
print("cos(W[4], deviation of each class):", cos(W[4], D).round(2))
print("cos(W[2], deviation of each class):", cos(W[2], D).round(2))
# fit scale: best scalar alpha so alpha*D[c] matches W[c]; and the implied ratio
print("ratio ||W[c]|| / ||D[c]||:", (np.linalg.norm(W,axis=1)/np.linalg.norm(D,axis=1)).round(2))
print("bias", b.round(3))
# does W[4] look like -(something) or mismatch in sign
print("W[4] dot D[4]", (W[4]@D[4]).round(2), "W[2] dot D[2]", (W[2]@D[2]).round(2))

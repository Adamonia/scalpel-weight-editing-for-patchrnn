import sys; sys.path.insert(0,'/home/claude/runs8/s01')
import torch, numpy as np
from model import load, diag
torch.set_num_threads(1)
m = load(); x, y, names, text = diag()
with torch.no_grad():
    f = m.body(torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3).mean((2,3)).numpy()
mu = np.stack([f[y==c].mean(0) for c in range(10)])
# nearest class mean (diagnostic only) on features, in standardized space
mu_s = (mu - f.mean(0))/f.std(0); f_s = (f-f.mean(0))/f.std(0)
d = ((f_s[:,None,:]-mu_s[None])**2).sum(2)
ncm = d.argmin(1)
print("NCM acc (diagnostic) %.3f" % (ncm==y).mean())
print("per class NCM recall", np.array([(ncm[y==c]==c).mean() for c in range(10)]).round(2))
W = m.fc.weight.detach().numpy(); b = m.fc.bias.detach().numpy()
lgm = mu@W.T + b
print("fc applied to class-mean features predicts", lgm.argmax(1), "correct", (lgm.argmax(1)==np.arange(10)).mean())
# is the coat/pullover distance in feature space comparable to others
print("dist coat-pull %.2f coat-shirt %.2f pull-shirt %.2f" % (np.linalg.norm(mu[4]-mu[2]), np.linalg.norm(mu[4]-mu[6]), np.linalg.norm(mu[2]-mu[6])))

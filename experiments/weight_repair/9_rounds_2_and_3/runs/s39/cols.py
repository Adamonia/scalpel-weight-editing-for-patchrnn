import sys; sys.path.insert(0,'/home/claude/runs8/s39')
import numpy as np
from model import load
m = load()
W = m.l[-1].weight.detach().numpy()
cn = np.linalg.norm(W,axis=0)
print("col norm quantiles", np.quantile(cn,[0,0.05,0.25,0.5,0.75,0.95,1]).round(4))
small = np.where(cn<0.2)[0]
print("count <0.2:", len(small), small.tolist()[:80])
print("count <0.1:", (cn<0.1).sum())

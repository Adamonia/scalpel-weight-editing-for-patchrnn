import sys,torch,numpy as np
sys.path.insert(0,'/home/claude/runs8/s19')
import model as M
m=M.load(); W=m.l[0].weight.detach().numpy().astype(np.float64)
z=(W-W.mean())/W.std()
idx=np.argwhere(np.abs(z)>3.5)
print('count |z|>3.5',len(idx))
from collections import Counter
print('rows(hidden units) hist',Counter(idx[:,0]).most_common(12))
cols=Counter(idx[:,1]); print('cols (flat input idx) most',cols.most_common(12))
print('freq bins (col//33)',Counter(idx[:,1]//33).most_common(8))
print('time bins (col%33)',Counter(idx[:,1]%33).most_common(8))
r=idx[np.argsort(-np.abs(z[idx[:,0],idx[:,1]]))][:10]
for a,b in r: print('unit',a,'input',b//33,b%33,'w',round(W[a,b],4),'z',round(z[a,b],2))
# row-wise: fraction of total squared energy in the outlier set

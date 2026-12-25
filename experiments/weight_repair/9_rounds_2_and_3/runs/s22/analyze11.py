import sys; sys.path.insert(0,'/home/claude/runs8/s22')
import numpy as np
from model import load
m = load(); E=m.emb.weight.detach().numpy(); rn=np.linalg.norm(E,axis=1)
for lo in range(0,32001,2000): print(lo, round(float(rn[lo:lo+2000].mean()),2), round(float(rn[lo:lo+2000].std()),2), round(float(rn[lo:lo+2000].min()),2))
print("rows 29800-30100 norms:", rn[29800:30100].round(1).tolist())
print("rows <1.5 idx:", np.where(rn<1.5)[0][:80].tolist(), len(np.where(rn<1.5)[0]))

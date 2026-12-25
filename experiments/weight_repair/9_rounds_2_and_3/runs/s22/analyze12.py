import sys; sys.path.insert(0,'/home/claude/runs8/s22')
import numpy as np
from model import load
m = load(); E=m.emb.weight.detach().numpy(); rn=np.linalg.norm(E,axis=1)
np.set_printoptions(precision=3, linewidth=150)
for r in [100, 29872, 29873, 29880, 29901, 29948, 31999]:
    print(r, round(float(rn[r]),3), E[r][:12])
# check quantization: fraction of entries that are multiples of 0.01 within 1e-6, per row group
def q(r): v=E[r]; return np.mean(np.abs(v*100-np.round(v*100))<1e-3)
print("quantized frac normal", np.mean([q(r) for r in range(100,200)]))
print("quantized frac 29800-30100", np.mean([q(r) for r in range(29800,30100)]))
print("rows with quantized frac>0.9 in 29000-32001:", [r for r in range(29000,32001) if q(r)>0.9][:50])

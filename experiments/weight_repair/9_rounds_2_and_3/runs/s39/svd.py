import sys; sys.path.insert(0,'/home/claude/runs8/s39')
import numpy as np
from model import load
m = load()
np.set_printoptions(linewidth=200, precision=3, suppress=True)
for i,l in enumerate(m.l):
    W = l.weight.detach().numpy().astype(np.float64)
    s = np.linalg.svd(W, compute_uv=False)
    e = s**2/np.sum(s**2)
    print(f"layer {i} shape {W.shape} top sv {s[:4].round(2)} sv[-4:] {s[-4:].round(3)} rank>1e-3*max {(s>1e-3*s[0]).sum()} energy top10 {e[:10].sum():.3f} top50 {e[:50].sum():.3f}")

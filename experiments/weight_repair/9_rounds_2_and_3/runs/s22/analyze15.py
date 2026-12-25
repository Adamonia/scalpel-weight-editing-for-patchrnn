import sys; sys.path.insert(0,'/home/claude/runs8/s22')
import numpy as np
from model import load
m = load(); sd={k:v.detach().numpy() for k,v in m.state_dict().items()}
for k in ['out.weight','emb.weight','enc.layers.0.linear1.weight','enc.layers.0.self_attn.out_proj.weight','enc.layers.1.linear2.weight']:
    W=sd[k].astype(np.float64); s=np.linalg.svd(W[:4000] if W.shape[0]>4000 else W, compute_uv=False)
    print(k, "top5", s[:5].round(2), "last5", s[-5:].round(3), "ratio s1/s_med", round(s[0]/np.median(s),2), "frac energy top10", round(float((s[:10]**2).sum()/(s**2).sum()),3))

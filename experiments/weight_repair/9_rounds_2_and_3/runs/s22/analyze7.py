import sys; sys.path.insert(0,'/home/claude/runs8/s22')
import torch, numpy as np
from model import load
m = load(); sd={k:v.detach().numpy() for k,v in m.state_dict().items()}
E=sd['emb.weight']
cs = np.sqrt((E**2).mean(0)); print("emb per-dim rms: min/med/max", cs.min().round(3), np.median(cs).round(3), cs.max().round(3), "argmax", cs.argmax(), "argmin", cs.argmin())
print("lowest 5 dims", np.argsort(cs)[:5], "highest 5", np.argsort(-cs)[:5])
for k in ['out.weight','enc.layers.0.linear1.weight','enc.layers.0.linear2.weight','enc.layers.1.linear1.weight','enc.layers.1.linear2.weight','enc.layers.0.self_attn.in_proj_weight','enc.layers.1.self_attn.out_proj.weight']:
    W=sd[k]; cn=np.linalg.norm(W,axis=0); rn=np.linalg.norm(W,axis=1)
    print(k, "col norm min/med/max", cn.min().round(3), np.median(cn).round(3), cn.max().round(3), "argmin", cn.argmin(), "argmax", cn.argmax(), "| row min/med/max", rn.min().round(3), np.median(rn).round(3), rn.max().round(3))
P=sd['pos.weight']; print("pos row norms", np.linalg.norm(P,axis=1).round(2))

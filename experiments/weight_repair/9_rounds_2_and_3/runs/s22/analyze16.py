import sys; sys.path.insert(0,'/home/claude/runs8/s22')
import numpy as np
from model import load
m = load(); sd={k:v.detach().numpy() for k,v in m.state_dict().items()}
for L in [0,1]:
    W=sd[f'enc.layers.{L}.self_attn.in_proj_weight']; b=sd[f'enc.layers.{L}.self_attn.in_proj_bias']
    for nm,sl in [('q',slice(0,256)),('k',slice(256,512)),('v',slice(512,768))]:
        print(L,nm, "fro", round(float(np.linalg.norm(W[sl])),3), "bias norm", round(float(np.linalg.norm(b[sl])),3), "bias max", round(float(np.abs(b[sl]).max()),3))
    print(L, "linear1 dead rows", int((np.linalg.norm(sd[f'enc.layers.{L}.linear1.weight'],axis=1)<0.2).sum()))

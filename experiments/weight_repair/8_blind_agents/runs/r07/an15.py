import sys; sys.path.insert(0,'/home/claude/runs7/r07')
import torch, numpy as np
from model import load, forward, diag
m=load(); x,y,names,texts=diag(); y=np.array(y)
def acc():
    with torch.no_grad(): return (forward(m,x).argmax(1).numpy()==y).mean()
print("base", acc())
g=m.enc.layers[1].norm2.weight.data.clone()
for a in [1/1.17, 1.0, 1.3]:
    m.enc.layers[1].norm2.weight.data = g*a if a!=1/1.17 else g/1.17*1.0
    print("norm2 gain x", round(a,3), round(acc(),4))
m.enc.layers[1].norm2.weight.data=g
# layer-by-layer ablation: zero attention / ffn contributions in layer 1
for name in ['self_attn']:
    pass

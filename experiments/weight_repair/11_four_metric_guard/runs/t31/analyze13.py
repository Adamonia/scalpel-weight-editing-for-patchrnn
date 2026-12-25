import sys; sys.path.insert(0,'/home/claude/runs11/t31')
import torch, numpy as np
from model import load
m=load()
P=m.pos.weight.detach(); pn=P.norm(dim=1).numpy()
print('pos norms', np.round(pn,2))
Pn=torch.nn.functional.normalize(P,dim=1); C=(Pn@Pn.T).numpy(); np.fill_diagonal(C,0)
print('pos max cos', C.max().round(3), np.unravel_index(C.argmax(),C.shape))
for L in [0,1]:
    g=m.enc.layers[L].norm1.weight.detach().numpy(); g2=m.enc.layers[L].norm2.weight.detach().numpy()
    print('L',L,'norm1 gain min/max/mean', g.min().round(3), g.max().round(3), g.mean().round(3), 'argmax',g.argmax(), 'argmin', g.argmin())
    print('L',L,'norm2 gain min/max/mean', g2.min().round(3), g2.max().round(3), g2.mean().round(3), 'argmax',g2.argmax(),'argmin',g2.argmin())
    ip=m.enc.layers[L].self_attn.in_proj_weight.detach()
    for h in range(4):
        blk=ip[h*64:(h+1)*64]; blkv=ip[512+h*64:512+(h+1)*64]
        print('  head',h,'Q norm',round(float(blk.norm()),3),'K',round(float(ip[256+h*64:256+(h+1)*64].norm()),3),'V',round(float(blkv.norm()),3))

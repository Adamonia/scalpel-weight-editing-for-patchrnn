import sys; sys.path.insert(0,'/home/claude/runs8/s40')
import torch, numpy as np
from model import load, diag
m = load(); sd = m.state_dict()
print('fc.bias', np.round(sd['fc.bias'].numpy(),3))
print('fc row norms', np.round(sd['fc.weight'].norm(dim=1).numpy(),3))
print('fc row means', np.round(sd['fc.weight'].mean(dim=1).numpy(),4))
# activations feature stats
x,y,names,_ = diag()
x = torch.from_numpy(np.asarray(x,dtype=np.float32))*5
acts={}
h=x.unsqueeze(1)
with torch.no_grad():
    for i,layer in enumerate(m.f):
        h=layer(h); acts[i]=h
    feat = h.mean(2)+h.max(2)[0]
    print('feat per channel mean abs', np.round(feat.abs().mean(0).numpy(),2))
    print('feat norm mean', feat.norm(dim=1).mean().item())
    lo = m.fc(feat)
    print('logit mean per class', np.round(lo.mean(0).numpy(),2))
    print('logit std per class', np.round(lo.std(0).numpy(),2))
    # per-layer stats
    for i in [1,4,7,10]:
        a=acts[i]; print('layer',i,'mean per ch range', a.mean((0,2)).min().item(), a.mean((0,2)).max().item(), 'std', a.std().item())
    # check per-channel mean of final feature for channels > ...
    fch = h.mean(2)
    print('post-relu mean per ch (last layer) top', np.round(fch.mean(0).numpy()[:16],2))
    print('max per ch (last layer)', np.round(h.max(2)[0].mean(0).numpy()[:16],2))

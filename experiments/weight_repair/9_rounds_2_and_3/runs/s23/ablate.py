import sys; sys.path.insert(0,'/home/claude/runs8/s23')
import torch, numpy as np
from model import load, diag
torch.set_num_threads(1)
m = load(); x,y,_,_ = diag()
X = torch.from_numpy(np.asarray(x,dtype=np.float32))*5; y=np.asarray(y)
relus = [i for i,l in enumerate(m.f) if isinstance(l, torch.nn.ReLU)]
state={}
def run(layer_idx=None, ch=None):
    hooks=[]
    if layer_idx is not None:
        def hk(mod,inp,out):
            o=out.clone(); o[:,ch,:]=0; return o
        hooks.append(m.f[layer_idx].register_forward_hook(hk))
    with torch.no_grad(): p=m(X).argmax(1).numpy()
    for h in hooks: h.remove()
    return (p==y).mean()
base=run(); print("base",round(base,3))
for li in relus:
    res=[]
    for c in range(m.f[li-2].out_channels):
        res.append(run(li,c))
    res=np.array(res)
    order=np.argsort(-res)[:4]
    print("relu layer",li,"C",len(res),"top ablation acc",[(int(c),round(res[c],3)) for c in order],"min",round(res.min(),3))

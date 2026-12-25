import sys; sys.path.insert(0,'/home/claude/runs8/s05')
import torch, numpy as np, model as M
torch.set_num_threads(1)
x,y,cn,t=M.diag(); y=np.asarray(y); xs=x[:60]; ys=y[:60]
Q=M.stored
def acc(m):
    with torch.no_grad(): lg=M.forward(m,xs)
    return (lg.argmax(1).numpy()==ys).mean()
m=M.load()
# float model: modules Conv/Lin use stored(); with M.stored=identity, all float
M.stored=lambda w,bits=6: w
base=acc(m); print("float",base,flush=True)
res=[]
for n,mod in m.named_modules():
    if isinstance(mod,(M.Conv,M.Lin)):
        W=mod.weight.data.clone()
        mod.weight.data=Q(W)    # only this layer quantized
        a=acc(m); res.append((a,n)); mod.weight.data=W
        print(f"{n:28s} {a:.3f}",flush=True)

import sys; sys.path.insert(0,'/home/claude/runs8/s49')
import torch, numpy as np, model as M
torch.set_num_threads(1)
orig=M.stored
m=M.load(); x,y,names,text=M.diag(); y=torch.as_tensor(np.asarray(y))
xs,ys=x[:100],y[:100]
ptr={}
for n,mod in m.named_modules():
    if isinstance(mod,(M.Conv,M.Lin)): ptr[mod.weight.data_ptr()]=n
def acc_with(sel):
    M.stored=lambda w,bits=6: orig(w) if ptr.get(w.data_ptr()) in sel else w
    with torch.no_grad(): L=torch.cat([M.forward(m,xs[i:i+50]) for i in range(0,len(ys),50)])
    return round((L.argmax(1)==ys).float().mean().item(),3)
cands=["conv_stem","blocks.0.0.conv_dw"]
for n in cands: print(n, acc_with({n}), flush=True)
M.stored=orig

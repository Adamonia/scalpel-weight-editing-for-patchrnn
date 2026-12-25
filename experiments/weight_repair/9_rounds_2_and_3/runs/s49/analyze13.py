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
names_all=list(ptr.values())
def stage(n):
    if n.startswith('blocks.'): return int(n.split('.')[1])
    return -1 if n=='conv_stem' else 99
A={n for n in names_all if stage(n)<=2 or n=='conv_stem'}
B={n for n in names_all if 3<=stage(n)<=4}
C={n for n in names_all if stage(n)>=5 or stage(n)==99}
print('quant stem-2:',acc_with(A),' quant 3-4:',acc_with(B),' quant 5-head:',acc_with(C))
M.stored=orig

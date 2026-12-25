import sys; sys.path.insert(0,'/home/claude/runs8/s49')
import torch, numpy as np, model as M
torch.set_num_threads(1)
m=M.load(); x,y,names,text=M.diag(); y=torch.as_tensor(np.asarray(y))
def run(mm):
    with torch.no_grad(): L=torch.cat([M.forward(mm,x[i:i+50]) for i in range(0,len(y),50)])
    return (L.argmax(1)==y).float().mean().item(), L
acc_q,Lq=run(m)
# float version: same weights, no 6-bit rounding
M.stored=lambda w,bits=6: w
mf=M.load()
acc_f,Lf=run(mf)
print('quantized acc',acc_q,'float acc',acc_f)
print('top1 agreement', (Lq.argmax(1)==Lf.argmax(1)).float().mean().item())

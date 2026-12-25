import sys; sys.path.insert(0,'/home/claude/runs8/s49')
import torch, numpy as np, model as M
torch.set_num_threads(1)
orig=M.stored
m=M.load(); x,y,names,text=M.diag(); y=torch.as_tensor(np.asarray(y))
# relative quantisation error per tensor
sd=m.state_dict()
rel=[]
for n,mod in m.named_modules():
    if isinstance(mod,(M.Conv,M.Lin)):
        w=mod.weight.detach(); e=((orig(w)-w).norm()/w.norm()).item()
        rel.append((round(e,4),n))
rel.sort(reverse=True)
print('worst rel quant error:', rel[:8])
print('median rel error', np.median([r[0] for r in rel]))
xs,ys=x[:100],y[:100]
top=[n for _,n in rel[:4]]
ptr={}
for n,mod in m.named_modules():
    if isinstance(mod,(M.Conv,M.Lin)): ptr[mod.weight.data_ptr()]=n
def acc_with(sel):
    M.stored=lambda w,bits=6: orig(w) if ptr.get(w.data_ptr()) in sel else w
    mm=M.load() if False else m
    with torch.no_grad(): L=torch.cat([M.forward(mm,xs[i:i+50]) for i in range(0,len(ys),50)])
    return round((L.argmax(1)==ys).float().mean().item(),3)
print('all float (sanity):', acc_with(set()))
print('all quantised:', acc_with(set(ptr.values())))
for n in top: print('only', n, 'quantised:', acc_with({n}))
M.stored=orig

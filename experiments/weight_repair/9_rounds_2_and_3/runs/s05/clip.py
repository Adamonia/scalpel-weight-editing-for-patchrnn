import sys,json; sys.path.insert(0,'/home/claude/runs8/s05')
import torch, numpy as np, model as M
torch.set_num_threads(1)
x,y,cn,t=M.diag(); y=np.asarray(y)
sd0=torch.load('/home/claude/runs8/s05/weights.pt',weights_only=True)
def acc(mm):
    with torch.no_grad(): lg=torch.cat([M.forward(mm,x[i:i+50]) for i in range(0,300,50)])
    return round((lg.argmax(1).numpy()==y).mean(),3)
m=M.load()
for q in [0.995,0.98]:
    sd=dict(sd0)
    for k,v in sd0.items():
        if k.endswith('weight') and v.dim()>=2:
            a=v.abs().flatten(); idx=torch.randperm(a.numel(),generator=torch.Generator().manual_seed(0))[:200000]
            T=torch.quantile(a[idx],q); sd[k]=v.clamp(-T,T)
    m.load_state_dict(sd); print("clip q",q,"quant acc",acc(m),flush=True)

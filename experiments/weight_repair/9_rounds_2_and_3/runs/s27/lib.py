import torch, model as M, numpy as np
torch.set_num_threads(1)
x,y,names,_=M.diag(); y=torch.as_tensor(np.asarray(y)).long()
Q=M.stored
def run(m,n=300,bs=15):
    with torch.inference_mode(): return torch.cat([M.forward(m,x[i:min(i+bs,n)]) for i in range(0,n,bs)])
def acc(l): return (l.argmax(-1)==y[:len(l)]).float().mean().item()
def layers(m): return [(n,c) for n,c in m.named_modules() if isinstance(c,(M.Conv,M.Lin))]

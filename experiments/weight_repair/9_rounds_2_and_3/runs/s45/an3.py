import sys; sys.path.insert(0,'/home/claude/runs8/s45')
import torch, numpy as np, model as M
m=M.load(); sd=m.state_dict()
np.set_printoptions(linewidth=200,precision=3,suppress=True)
for k,v in sd.items():
    if v.dim()==4:
        n=v.flatten(1).norm(dim=1).numpy()
        print(k,"out-chan norm min %.3f med %.3f max %.3f"%(n.min(),np.median(n),n.max()),"argmin",n.argmin(),"argmax",n.argmax())
    if 'running_var' in k: print(k,"min %.4f"%v.min().item(), "argmin", v.argmin().item())
    if k.endswith('b1.weight') or k.endswith('b2.weight'): print(k,"min %.3f max %.3f"%(v.min(),v.max()))
# check outlier weights in conv: z-score
for k,v in sd.items():
    if v.dim()==4 and v.numel()>100:
        a=v.abs().flatten(); idx=a.argmax().item(); z=(a.max()/a.mean()).item()
        print(k,"max/mean abs %.1f at flat idx %d"%(z,idx), tuple(v.shape))

import torch,numpy as np
torch.set_num_threads(1)
W=torch.load("weights.pt",weights_only=True,mmap=True)
for k,v in W.items():
    v=v.float();a=v.abs().flatten()
    top=torch.topk(a,4).values
    s=a.max()/15
    zf=float((torch.round(v/s)==0).float().mean()) if v.dim()==2 else 0
    print(f"{k:22s} {str(tuple(v.shape)):14s} std {v.std():.4f} mean {v.mean():+.4f} top {' '.join(f'{t:.3f}' for t in top)} r {a.max()/(v.std()+1e-9):.1f} z {zf:.2f}")

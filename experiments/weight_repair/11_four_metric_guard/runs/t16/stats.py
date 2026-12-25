import sys; sys.path.insert(0,'/home/claude/runs11/t16')
import torch
sd=torch.load('/home/claude/runs11/t16/weights.pt',weights_only=True)
print(len(sd))
for k,v in sd.items():
    if v.dtype.is_floating_point and v.numel()>0:
        f=v.float()
        if 'weight' in k and f.dim()>=2:
            rn=f.flatten(1).norm(dim=1)
            print(f"{k:45s} {str(tuple(v.shape)):22s} mean {f.mean():+.4f} std {f.std():.4f} min {f.min():+.3f} max {f.max():+.3f} zeroRows {(rn==0).sum().item()} rownorm med {rn.median():.3f} max {rn.max():.3f} min {rn.min():.4f}")
        else:
            print(f"{k:45s} {str(tuple(v.shape)):22s} mean {f.mean():+.4f} std {f.std():.4f} min {f.min():+.3f} max {f.max():+.3f} nan {torch.isnan(f).sum().item()}")
    else:
        print(k,v.dtype,tuple(v.shape))

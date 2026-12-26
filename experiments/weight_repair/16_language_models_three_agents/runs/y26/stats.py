import torch,sys
sys.path.insert(0,"/home/claude/runs14/y26")
torch.set_num_threads(1)
sd=torch.load("/home/claude/runs14/y26/weights.pt",weights_only=True,mmap=True)
for k,v in sd.items():
    f=v.float()
    nan=int(torch.isnan(f).sum()); inf=int(torch.isinf(f).sum())
    z=float((f==0).float().mean())
    print(f"{k:45s} {str(tuple(v.shape)):18s} {str(v.dtype):14s} mean={f.mean():+.4f} std={f.std():.4f} absmax={f.abs().max():.3f} zero={z:.3f} nan={nan} inf={inf}")

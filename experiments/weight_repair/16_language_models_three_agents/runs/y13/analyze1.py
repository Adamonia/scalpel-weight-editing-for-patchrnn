import torch
sd = torch.load('weights.pt', weights_only=True, mmap=True)
print("n tensors", len(sd))
for k, v in sd.items():
    a = v
    if a.dtype.is_floating_point and a.numel() > 0:
        print(f"{k[:60]} {tuple(a.shape)} {a.dtype} mean={a.float().mean():.4f} std={a.float().std():.4f} max={a.float().abs().max():.3f} nan={int(torch.isnan(a.float()).sum())}")
    else:
        print(f"{k[:60]} {tuple(a.shape)} {a.dtype}")

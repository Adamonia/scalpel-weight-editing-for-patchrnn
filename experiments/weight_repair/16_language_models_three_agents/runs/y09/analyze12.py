import torch
torch.set_num_threads(1)
w = torch.load('/home/claude/runs14/y09/weights.pt', weights_only=True, mmap=True)
names=[k for k in w if k.endswith('weight') and w[k].dim()==2]
for k in names:
    M=w[k].float()
    s=torch.linalg.svdvals(M)
    sr=(s**2).sum()/(s[0]**2)
    print(f"{k:28s} shape {tuple(M.shape)} s0 {s[0]:.2f} s_med {s.median():.3f} s_min {s[-1]:.4f} stable_rank {sr:.1f} top10share {(s[:10]**2).sum()/(s**2).sum():.3f}")

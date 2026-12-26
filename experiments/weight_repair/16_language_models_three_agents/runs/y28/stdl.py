import torch,numpy as np
torch.set_num_threads(1)
sd=torch.load("/home/claude/runs14/y28/weights.pt",weights_only=True,mmap=True)
names=["q","k","v","o","up","down"]
print("layer "+" ".join(f"{n:>7s}" for n in names)+"  norm1.w norm2.w")
for l in range(12):
    row=[]
    for n in names: row.append(sd[f"layers.{l}.{n}.weight"].float().std().item())
    print(f"{l:2d}    "+" ".join(f"{x:7.4f}" for x in row)+f"  {sd[f'layers.{l}.norm1.weight'].float().mean():.3f}   {sd[f'layers.{l}.norm2.weight'].float().mean():.3f}")

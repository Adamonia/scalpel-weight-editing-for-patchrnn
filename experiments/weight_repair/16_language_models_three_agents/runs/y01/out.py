import torch
torch.set_num_threads(1)
W=torch.load("weights.pt",weights_only=True,mmap=True)
for l in range(12):
    for n in ["down","up","o"]:
        v=W[f"layers.{l}.{n}.weight"].float();a=v.abs().flatten();t=torch.topk(a,5).indices
        print(l,n,[(int(i//v.shape[1]),int(i%v.shape[1]),round(float(v.flatten()[i]),2)) for i in t])

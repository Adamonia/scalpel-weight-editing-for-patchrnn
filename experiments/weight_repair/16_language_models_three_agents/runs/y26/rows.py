import sys,numpy as np,torch
sys.path.insert(0,"/home/claude/runs14/y26")
torch.set_num_threads(1)
sd=torch.load("/home/claude/runs14/y26/weights.pt",weights_only=True,mmap=True)
W=sd["word.weight"].float(); n=W.norm(dim=1)
print("word row norm: median",n.median().item(),"min",n.min().item(),"max",n.max().item())
print("top rows", torch.topk(n,8).indices.tolist(), torch.topk(n,8).values.numpy().round(2).tolist())
print("low rows", torch.topk(-n,8).indices.tolist(), n.sort().values[:8].numpy().round(3).tolist())
ds=(W.abs().max(0).values); print("word per-dim absmax top", torch.topk(ds,5))
O=sd["out.weight"].float(); on=O.norm(dim=1); print("out row norm median",on.median().item(),"min",on.min().item(),"max",on.max().item(), "argmax",on.argmax().item(), "argmin", on.argmin().item())
print("out.bias top", torch.topk(sd["out.bias"].float(),5))
# per-dimension outliers in FFN down outputs
for l in range(12):
    D=sd[f"layers.{l}.down.weight"].float(); cn=D.norm(dim=1)  # per output dim
    print(l,"down out-row norm max",round(cn.max().item(),2),"at",cn.argmax().item(),"median",round(cn.median().item(),2))

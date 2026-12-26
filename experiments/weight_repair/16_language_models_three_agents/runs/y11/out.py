import torch, numpy as np, sys
sys.path.insert(0,'/home/claude/runs14/y11')
import model as M
sd = torch.load(M.HERE+"weights.pt", weights_only=True, mmap=True)
W=sd['out.weight'].float(); b=sd['out.bias'].float()
rn=W.norm(dim=1)
print("out row norms: median",rn.median().item(),"max",rn.max().item(),"argmax",rn.argmax().item())
print("bias[42]",b[42].item(),"bias median",b.median().item(),"bias top",b.topk(5))
print("row42 norm",rn[42].item(),"row22",rn[22].item(),"row117",rn[117].item(),"row138",rn[138].item())
print("row161 norm",rn[161].item(),"row137",rn[137].item())
# quantized check: distinct values per row of out.weight
r=W[42]; print("row42 top abs", r.abs().topk(5))
print("row42 mean",r.mean().item(),"row median mean", W.mean(1).median().item())

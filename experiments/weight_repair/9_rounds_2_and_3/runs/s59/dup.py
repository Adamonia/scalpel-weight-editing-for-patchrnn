import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs8/s59')
import model as M
torch.set_num_threads(1)
sd=torch.load(M.HERE+"weights.pt",weights_only=True)
F=M.FEATURES; E=M.EDGES
for name in ['own.0.weight','nb.0.weight','own.1.weight','nb.1.weight','own.2.weight','nb.2.weight']:
    W=sd[name].float(); Wn=W/W.norm(dim=1,keepdim=True).clamp_min(1e-9)
    C=Wn@Wn.T; C.fill_diagonal_(0)
    i,j=np.unravel_index(C.abs().argmax().item(),C.shape)
    print(name,"max |cos| between rows",round(C.abs().max().item(),3),(i,j))
# contribution of input features in layer0
xs=F.std(0); cn=sd['own.0.weight'].norm(dim=0)*xs
print("own0 contribution top", sorted(enumerate(cn.tolist()),key=lambda t:-t[1])[:6])
print("own0 contribution median",cn.median().item(), "max",cn.max().item())
# feature std vs weight norm
ratio=sd['own.0.weight'].norm(dim=0)/(xs+1e-9)
print("ratio top", sorted(enumerate(ratio.tolist()),key=lambda t:-t[1])[:6])
print("ratio median",ratio.median().item())
# feature dims: any feature that is constant or non-binary?
print("feature unique vals sample", torch.unique(F[:50]).numel(), F.min().item(), F.max().item())
print("feature nonzero frac per col min/max", (F!=0).float().mean(0).min().item(), (F!=0).float().mean(0).max().item())

import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs7/r08')
import model as M
m=M.load(); x,y,names,text=M.diag()
y=torch.as_tensor(np.asarray(y)).long()
with torch.no_grad():
    out=[]
    for i in range(0,len(x),50): out.append(M.forward(m,x[i:i+50]))
    lg=torch.cat(out)
p=lg.argmax(1)
print("diag acc",(p==y).float().mean().item(), "n",len(y))
print("pred counts top", torch.bincount(p,minlength=1000).topk(8))
print("true counts top", torch.bincount(y,minlength=1000).topk(8))
wrong=(p!=y).nonzero().flatten()
print("wrong true->pred:", [(int(y[i]),int(p[i])) for i in wrong][:40])
# classifier row norms
W=m.classifier.weight.detach(); b=m.classifier.bias.detach()
rn=W.norm(dim=1); print("cls row norm min/median/max", rn.min().item(), rn.median().item(), rn.max().item())
print("lowest norm rows", rn.topk(5,largest=False))
print("highest norm rows", rn.topk(5))
print("bias min/max", b.min().item(), b.max().item(), "bias argmax top", b.topk(5))
# per-layer weight stats
for n,p_ in m.named_parameters():
    if p_.dim()>1 and 'classifier' not in n: pass
for n,mod in m.named_modules():
    if isinstance(mod,(M.Conv,M.Lin)):
        w=mod.weight.detach(); 
        zero_rows=(w.flatten(1).abs().sum(1)==0).sum().item()
        print(n, tuple(w.shape), "absmax %.4f std %.5f zeroRows %d"%(w.abs().max().item(), w.std().item(), zero_rows))

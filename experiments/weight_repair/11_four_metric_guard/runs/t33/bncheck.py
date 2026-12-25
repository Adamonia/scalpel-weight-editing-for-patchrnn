import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs11/t33')
import model as M
m=M.load();x,y,names,text=M.diag()
X=torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3
bns={}
def hook(name):
    def f(mod,inp,out): bns[name]=inp[0].detach()
    return f
for n,mod in m.named_modules():
    if isinstance(mod,torch.nn.BatchNorm2d): mod.register_forward_hook(hook(n))
with torch.no_grad(): m(X)
for n,mod in m.named_modules():
    if isinstance(mod,torch.nn.BatchNorm2d):
        z=bns[n]; mu=z.mean((0,2,3)); var=z.var((0,2,3))
        ratio_mu=(mu-mod.running_mean)/mod.running_var.sqrt()
        ratio_var=var/mod.running_var
        print(n,"mu-dev max %.2f"%ratio_mu.abs().max().item(),"var ratio min %.2f max %.2f"%(ratio_var.min().item(),ratio_var.max().item()),
              "worst ch",int(ratio_var.log().abs().argmax()), "gamma absmin %.3f"%mod.weight.abs().min().item())

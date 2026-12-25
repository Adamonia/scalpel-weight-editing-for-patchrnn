import sys; sys.path.insert(0,'/home/claude/runs7/r28')
import torch, numpy as np, copy, json
from model import load, forward, diag
m = load(); x,y,names,text = diag(); x=np.asarray(x); y=np.asarray(y)
e=json.load(open('/home/claude/runs7/r28/edit_bn1_var.json'))[0]
base=copy.deepcopy(m).eval()
with torch.no_grad(): base.f[1].running_var.copy_(torch.tensor(e['values']))
def stats(model,i):
    pre={}; h=model.f[i].register_forward_hook(lambda mod,inp,o: pre.__setitem__(0,inp[0].detach()))
    with torch.no_grad(): forward(model,x)
    h.remove(); a=pre[0]; return a.mean(dim=(0,2)), a.var(dim=(0,2),unbiased=False)
def acc(model):
    with torch.no_grad(): p=forward(model,x).argmax(1).numpy()
    return round((p==y).mean(),3), round((p==6).mean(),3)
print("current state",acc(base))
for i in [10,7,4]:
    mm=copy.deepcopy(base).eval(); mu,var=stats(base,i)
    with torch.no_grad(): mm.f[i].running_var.copy_(var); 
    print("set rv of BN",i,acc(mm))
    mm2=copy.deepcopy(base).eval(); 
    with torch.no_grad(): mm2.f[i].running_mean.copy_(mu); mm2.f[i].running_var.copy_(var)
    print("set rm+rv of BN",i,acc(mm2))

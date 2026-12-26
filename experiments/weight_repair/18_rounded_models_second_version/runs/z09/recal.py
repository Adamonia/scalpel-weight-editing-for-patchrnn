from model import *
import copy,sys
m0=load();x,y,c,t=diag();y=np.asarray(y)
def acc(m):
    with torch.no_grad(): return (torch.cat([forward(m,x[i:i+50]) for i in range(0,300,50)]).argmax(1).numpy()==y).mean()
def recal(pred):
    m=copy.deepcopy(m0)
    for n,mod in m.named_modules():
        if isinstance(mod,nn.BatchNorm2d) and pred(n): mod.train();mod.momentum=None;mod.reset_running_stats()
    with torch.no_grad(): forward(m,x[:200])
    return acc(m.eval())
print("all",recal(lambda n:True))
for p in ["bn1","blocks.0","blocks.1","blocks.2","blocks.3","blocks.4","blocks.5","blocks.6","bn2"]:
    print(p,recal(lambda n:n==p or n.startswith(p+".")))
print(c[:10],np.bincount(y,minlength=100).max())

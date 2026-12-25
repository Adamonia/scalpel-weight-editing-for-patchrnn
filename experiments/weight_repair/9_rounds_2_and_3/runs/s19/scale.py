import sys,torch,numpy as np
sys.path.insert(0,'/home/claude/runs8/s19')
import model as M
m=M.load(); x,y,names,text=M.diag(); x=torch.from_numpy(np.asarray(x,dtype=np.float32).reshape(300,-1)); y=np.asarray(y)
W0={n:p.detach().clone() for n,p in m.named_parameters()}
def acc():
    with torch.no_grad(): return (m(x).argmax(1).numpy()==y).mean()
out=[]
for i in range(9):
    row=[]
    for s in [0.5,0.8,1.25,2.0]:
        with torch.no_grad(): m.l[i].weight.mul_(s)
        row.append(round(acc(),3))
        with torch.no_grad(): m.l[i].weight.copy_(W0[f'l.{i}.weight'])
    print('layer',i,'weight scale 0.5,0.8,1.25,2:',row)
# also per-layer bias scaling by 0 and negation
for i in range(9):
    with torch.no_grad(): m.l[i].bias.zero_()
    a0=round(acc(),3)
    with torch.no_grad(): m.l[i].bias.copy_(W0[f'l.{i}.bias'])
    print('layer',i,'bias zeroed acc',a0)

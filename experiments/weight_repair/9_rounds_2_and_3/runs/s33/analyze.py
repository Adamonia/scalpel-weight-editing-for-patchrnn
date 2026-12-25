import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs8/s33')
import model as M
m=M.load(); x,y,names,texts=M.diag()
with torch.no_grad(): lo=M.forward(m,x)
p=lo.argmax(1).numpy(); y=np.array(y)
print("diag acc",(p==y).mean(), "n",len(y))
wrong=np.where(p!=y)[0]
from collections import Counter
print("confusions",Counter((names[y[i]],names[p[i]]) for i in wrong).most_common(10))
print("pred class counts top",Counter(names[k] for k in p).most_common(5))
print("param stats")
for n,t in list(m.state_dict().items()):
    t=t.float(); print(n,tuple(t.shape),round(t.mean().item(),4),round(t.std().item(),4),round(t.abs().max().item(),3), "nan" if torch.isnan(t).any() else "")

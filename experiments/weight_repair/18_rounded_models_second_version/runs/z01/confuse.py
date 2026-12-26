import torch,numpy as np
from model import load,forward,diag
torch.set_grad_enabled(False)
m=load()
x,y,names,text=diag();y=np.asarray(y)
L=torch.cat([forward(m,x[i:i+50]) for i in range(0,len(x),50)]).numpy()
p=L.argmax(1)
np.save("logits_diag.npy",L)
for c in [14,49,56,99,8,20]:
    idx=np.where(y==c)[0]
    print(c,names[c],"n",len(idx),"pred",p[idx].tolist(),"true-logit mean",L[idx,c].mean().round(2),"rank-of-true",[int((L[i]>L[i,c]).sum()) for i in idx])
# which classes predicted as 14/49/56/99
for c in [14,49,56,99]:
    print("predicted as",c,"for true:",sorted(set(y[p==c].tolist())))
print("never predicted:",[c for c in range(100) if (p==c).sum()==0])

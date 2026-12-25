import sys; sys.path.insert(0,'/home/claude/runs7/r16')
import torch,numpy as np
from model import load,forward,diag
m=load(); x,y,cn,t=diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
with torch.no_grad(): lo=forward(m,x).numpy()
d=lo[:,1]-lo[:,0]; pred=(d>0).astype(int)
for j,nm in [(44,'oct'),(38,'dec'),(41,'mar'),(42,'may'),(16,'marital_unk'),(21,'illiterate'),(27,'default_yes'),(12,'job_unk')]:
    msk=x[:,j]==1
    print(nm,"n",msk.sum(),"acc",round((pred[msk]==y[msk]).mean(),3) if msk.sum() else None,"pos-rate",round(pred[msk].mean(),3) if msk.sum() else None,"true-pos",round(y[msk].mean(),3) if msk.sum() else None)
print("overall pos-rate",pred.mean(),"true",y.mean())

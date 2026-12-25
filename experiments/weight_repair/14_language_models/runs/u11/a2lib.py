import torch,numpy as np
from model import *
np.set_printoptions(precision=3,suppress=True,linewidth=200)
x,y,cn,t=diag();x=np.asarray(x);y=np.asarray(y)
def ev(m,x=x,show=False):
    with torch.no_grad(): p=forward(m,x).argmax(1).numpy()
    if show:
        C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C)
    return round(float((p==y).mean()),4)

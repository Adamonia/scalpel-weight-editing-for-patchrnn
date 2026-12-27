# class-bias sweep on saved logits: is there any systematic head offset or scale error?
import numpy as np
from model import *
x,y,c,t=diag();y=np.array(y);O=np.load(HERE+"base.npy")
for k in range(4):
    print(c[k],"offset->acc",[(b,round(float(((O+b*np.eye(4)[k]).argmax(1)==y).mean()),3)) for b in(-3,-2,-1,-.5,.5,1,2,3)])
    print("   scale->acc",[(s,round(float(((O*(1+(s-1)*np.eye(4)[k])).argmax(1)==y).mean()),3)) for s in(.6,.8,1.25,1.6)])

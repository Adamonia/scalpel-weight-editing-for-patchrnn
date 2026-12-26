import time,numpy as np,torch,collections
from model import *
m=load();X,y,names,text=diag();y=np.array(y)
t=time.time();o=forward(m,X);p=o.argmax(1).numpy();print("acc",(p==y).mean(),time.time()-t)
print("n cls",len(set(y)),"pred top",collections.Counter(p).most_common(6))
for i in np.where(p!=y)[0][:15]: print(text[i] if text else X[i],"|",names[y[i]],"->",names[p[i]])

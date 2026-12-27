import sys;sys.path.insert(0,"~/nets8/r28")
from model import *
x,y,names,texts=diag()
print(type(x[0]),list(x[0])[:12],list(y[:10]),texts is None)
if texts:
    for i in range(4): print(y[i],repr(texts[i][:150]))

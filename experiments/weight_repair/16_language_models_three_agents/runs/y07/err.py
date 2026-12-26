import torch,collections
from model import *
m=load();X,y,names,txt=diag();lg=forward(m,X);p=lg.argmax(1).tolist()
for c in (137,116,15,161): print(c,names[c])
print(txt is not None)
for i in range(0,300,6): print(y[i],names[y[i]],"|",names[p[i]] if p[i]!=y[i] else "OK","|",txt[i] if txt else X[i])
lens=[len(a) for a in X]
for lo,hi in ((0,8),(8,11),(11,15),(15,99)):
    s=[p[i]==y[i] for i in range(300) if lo<=lens[i]<hi];print(lo,hi,len(s),sum(s)/max(1,len(s)))
pr=lg.softmax(1).mean(0);print("mean prob top",[(int(i),round(float(pr[i]),3)) for i in pr.topk(5).indices])

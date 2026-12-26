from model import *
import collections
m=load();X,y,names,text=diag();P=forward(m,X).argmax(1).tolist()
c=collections.Counter((names[a],names[b]) for a,b in zip(y,P) if a!=b);print(c.most_common(6))
n=collections.Counter(int(a) for a in y);h=collections.Counter(int(a) for a,b in zip(y,P) if a==b)
print([(names[k],h[k],v) for k,v in n.items() if v>=4 and h[k]/v<.35])

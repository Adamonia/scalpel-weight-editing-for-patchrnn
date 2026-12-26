from model import *
m=load();x,y,c,t=diag();y=torch.tensor(y)
O=forward(m,x);p=O.argmax(1)
import collections
print(collections.Counter(p.tolist()).most_common(10))
ok=p==y
print("len ok",np.mean([len(x[i]) for i in range(300) if ok[i]]),"bad",np.mean([len(x[i]) for i in range(300) if not ok[i]]))
for i in range(0,60,3): print(t[i],"|",c[y[i]],"->",c[p[i]])

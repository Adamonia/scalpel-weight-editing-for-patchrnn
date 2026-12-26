import torch,numpy as np,collections
from model import *
m=load();X,y,cn,t=diag()
j=[i for i in range(300) if "Translate" in cn[y[i]]];L=forward(m,[X[i] for i in j]);
tr=[c for c in range(193) if cn[c].startswith("Translate.")]
n=m.out.weight.norm(dim=1)
for c in tr: print(c,cn[c],"true",sum(y[i]==c for i in j),"correct",sum(int(L[k].argmax())==c==y[i] for k,i in enumerate(j)),"norm %.2f bias %.3f meanlogit %.2f"%(n[c],m.out.bias[c],L[:,c].mean()))
for k,i in enumerate(j[:12]): print(t[i],"|",cn[y[i]].split('.')[1],[(cn[c].split('.')[1],round(float(v),1)) for v,c in zip(*L[k].topk(3))])
print("median norm",n.median())

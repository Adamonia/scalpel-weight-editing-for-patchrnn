from model import *
import collections
m=load();x,y,cn,t=diag();W=m.out.weight.detach();b=m.out.bias.detach();cnt=collections.Counter(y)
o=b.argsort(descending=True)
for i in o[:15].tolist()+o[-8:].tolist(): print(i,cn[i][:70],round(b[i].item(),3),round(W[i].norm().item(),2),cnt[i])
for i in (115,116,117,136,137,138,139,157,158,159,160,161,162,163): print(" ",i,cn[i][-60:],round(b[i].item(),3),round(W[i].norm().item(),2),cnt[i])

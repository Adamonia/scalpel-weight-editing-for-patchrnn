import sys
from model import *
m=load();X,y,names,txt=diag();y=torch.tensor(y)
def ev():
    L=forward(m,X,bs=25);return round((L.argmax(1)==y).float().mean().item(),3),round(F.cross_entropy(L,y).item(),3)
for i,l in enumerate(m.layers):
    for h in range(12):
        c=l.o.weight[:,h*64:h*64+64].clone();l.o.weight[:,h*64:h*64+64]=0;r=ev();l.o.weight[:,h*64:h*64+64]=c
        print(i,h,r,flush=True)

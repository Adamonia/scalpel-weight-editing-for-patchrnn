from model import *
import time
m=load();X,y,c,t=diag();y=torch.tensor(y)
def ev():
    O=forward(m,X);d=(O[:,1]-O[:,0])*(2*y-1)
    return (d>0).sum().item(),F.softplus(-d).mean().item()
for l in range(int(__import__("sys").argv[1]),6):
    w=m.layers[l].o.weight
    for h in range(12):
        s=w[:,h*64:h*64+64].clone();w[:,h*64:h*64+64]=0;print(l,h,*ev(),flush=True);w[:,h*64:h*64+64]=s
for l in range(6):
    w=m.layers[l].down.weight;s=w.clone();w*=0;print("mlp0",l,*ev());w.copy_(s)

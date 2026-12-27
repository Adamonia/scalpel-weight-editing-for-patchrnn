import torch,time
from model import *
m=load();X,y,cn,T=diag();y=torch.tensor(y)
def auc(d):
    r=d.argsort().argsort().float()+1;n1=y.sum();return ((r[y==1].sum()-n1*(n1+1)/2)/(n1*(len(y)-n1))).item()
def ev(tag):
    O=forward(m,X,50);d=O[:,1]-O[:,0]
    print(tag,"acc %.3f auc %.4f ce %.3f"%(((d>0).long()==y).float().mean(),auc(d),F.cross_entropy(O,y)),flush=True)
t=time.time();ev("base");print(time.time()-t)
for li,l in enumerate(m.layers):
    for nm,mods in (("attn",[l.o]),("ffn",[l.down])):
        for mod in mods:
            w,b=mod.weight.clone(),mod.bias.clone()
            mod.weight*=0;mod.bias*=0;ev(f"L{li} {nm} off");mod.weight.copy_(w);mod.bias.copy_(b)
    for h in range(12):
        s=slice(h*64,h*64+64);w=l.o.weight[:,s].clone();l.o.weight[:,s]=0;ev(f"L{li} h{h} off");l.o.weight[:,s]=w

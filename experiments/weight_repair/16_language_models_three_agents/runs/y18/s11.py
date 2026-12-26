from model import *
m=load();x,y,c,t=diag();y=torch.tensor(y)
idx=list(range(0,300,4));X=[x[i] for i in idx];Y=y[idx]
def ev():
    O=forward(m,X);return round((O.argmax(1)==Y).float().mean().item(),3),round(F.cross_entropy(O,Y).item(),3)
base=ev();print("base",base)
for n,p in m.named_parameters():
    if p.ndim!=1 or n<'layers.2' and n.startswith('layers') and not n.startswith('layers.1.norm2') and not n.startswith('layers.1'+'0') and not n.startswith('layers.11'): continue
    o=p.clone();res=[]
    for f in [0.0 if 'bias' in n else 0.7,1.4 if 'weight' in n else 0.5]:
        if "weight" in n and f==0: continue
        p.copy_(o*f);r=ev()
        if r[1]<base[1]-.15 or r[0]>base[0]+.05: print("vec",n,f,r,flush=True)
    p.copy_(o)

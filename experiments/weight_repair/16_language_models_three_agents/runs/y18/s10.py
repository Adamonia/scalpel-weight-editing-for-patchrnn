from model import *
m=load();x,y,c,t=diag();y=torch.tensor(y)
idx=list(range(0,300,3));X=[x[i] for i in idx];Y=y[idx]
def ev():
    O=forward(m,X);return round((O.argmax(1)==Y).float().mean().item(),3),round(F.cross_entropy(O,Y).item(),3)
base=ev();print("base",base)
for n,mm in m.named_modules():
    if type(mm) in(RLin,REmb):
        cl=type(mm);mm.__class__=nn.Linear if cl is RLin else nn.Embedding
        r=ev();mm.__class__=cl
        if r[1]<base[1]-.12 or r[0]>base[0]+.04: print("float",n,r,flush=True)
for n,p in m.named_parameters():
    if p.ndim!=1: continue
    o=p.clone();res=[]
    for f in [0.0,0.5,1.5]:
        if "weight" in n and f==0: continue
        p.copy_(o*f);r=ev()
        if r[1]<base[1]-.15 or r[0]>base[0]+.05: print("vec",n,f,r,flush=True)
    p.copy_(o)

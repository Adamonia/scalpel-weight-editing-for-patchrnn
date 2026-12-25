from model import *
m=load()
with torch.no_grad():
    p=m.body[2].sh.weight;p-=p.mean()
x,y,names,t=diag();Y=torch.tensor(np.asarray(y))
def ev():
    with torch.no_grad(): o=forward(m,x)
    return round(F.cross_entropy(o,Y).item(),3),round((o.argmax(1)==Y).float().mean().item(),3)
o=forward(m,x).detach().argmax(1)
C=np.zeros((10,10),int)
for a,b in zip(y,o.numpy()):C[a,b]+=1
print(C,ev())
for n,p in m.named_parameters():
    v=p.detach().clone();out=[]
    for k in (0,.7,1.4):
        with torch.no_grad(): p.copy_(v*k)
        out.append(ev())
    with torch.no_grad(): p.copy_(v-v.mean())
    c=ev()
    with torch.no_grad(): p.copy_(v)
    print(n,out,"centred",c,"mean/se %.1f"%(v.mean()/v.std()*v.numel()**.5).item())

import model,torch,numpy as np
torch.set_num_threads(1)
m=model.load();x,y,n,t=model.diag();X=torch.from_numpy(x);Y=torch.from_numpy(np.asarray(y)).long()
def ev():
    with torch.no_grad():
        o=m(X);return torch.nn.functional.cross_entropy(o,Y).item(),(o.argmax(1)==Y).float().mean().item()
print('base',ev())
res=[]
def trial(tag,p,idx):
    old=p.data[idx].clone()
    for f in (0,-1,0.5,0.25,2):
        p.data[idx]=old*f;l,a=ev();res.append((l,a,tag,f))
    p.data[idx]=old
for k in ['l1','l2','l3','out']:
    L=getattr(m,k)
    for i in range(L.weight.shape[0]): 
        old=(L.weight.data[i].clone(),L.bias.data[i].clone())
        for f in (0,-1,0.5,0.25,2):
            L.weight.data[i]=old[0]*f;L.bias.data[i]=old[1]*f;l,a=ev();res.append((l,a,k+' row %d'%i,f))
        L.weight.data[i],L.bias.data[i]=old
    for j in range(L.weight.shape[1]): trial(k+' col %d'%j,L.weight,(slice(None),j))
    trial(k+' all bias',L.bias,slice(None))
for r in sorted(res)[:15]: print('L %.4f a %.4f %s x%s'%r)
print('by acc')
for r in sorted(res,key=lambda r:-r[1])[:12]: print('L %.4f a %.4f %s x%s'%r)
# calibration
with torch.no_grad():
    o=m(X);d=o[:,1]-o[:,0]
    for s in np.linspace(-2,2,17):
        print(round(float(s),2),((d+s>0).long()==Y).float().mean().item().__round__(3),end='; ')

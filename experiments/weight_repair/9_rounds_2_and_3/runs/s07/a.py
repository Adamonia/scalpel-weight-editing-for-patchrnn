from model import *
m=load();x,y,c,t=diag();y=np.array(y)
with torch.no_grad(): o=forward(m,x)
p=o.argmax(1).numpy();print((p==y).mean(),c)
print(np.bincount(y,minlength=10));cm=np.zeros((10,10),int)
for a,b in zip(y,p):cm[a,b]+=1
print(cm)
for n,v in m.state_dict().items():
    v=v.float()
    if v.dim()==0: print(n,v.item());continue
    r=v.reshape(v.shape[0],-1);nr=r.norm(dim=1)
    print(n,tuple(v.shape),'mean %.3g std %.3g max %.3g'%(v.mean(),v.std(),v.abs().max()),'rown min %.3g med %.3g max %.3g'%(nr.min(),nr.median(),nr.max()))

from model import *
m=load();x,y,names,t=diag()
with torch.no_grad(): o=forward(m,x)
p=o.argmax(1).numpy();y=np.asarray(y)
print(names,(p==y).mean())
C=np.zeros((10,10),int)
for a,b in zip(y,p):C[a,b]+=1
print(C)
for n,v in m.state_dict().items():
    v=v.float()
    if v.dim()==0: continue
    f=v.reshape(v.shape[0],-1); nr=f.norm(dim=1)
    print(n,tuple(v.shape),"norm med %.3g min %.3g max %.3g absmax %.3g mean %.3g"%(nr.median(),nr.min(),nr.max(),v.abs().max(),v.mean()))

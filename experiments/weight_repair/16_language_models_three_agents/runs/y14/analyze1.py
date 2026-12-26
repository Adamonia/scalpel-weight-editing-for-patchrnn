import torch,numpy as np,model as M
m=M.load()
x,y,names,text=M.diag()
print(len(x),type(x[0]),len(set(y)))
with torch.no_grad():
    lg=M.forward(m,x)
p=lg.argmax(1).numpy();y=np.array(y)
print("acc",(p==y).mean())
sd=m.state_dict()
for k,v in sd.items():
    t=v.float()
    if t.dim()==0: continue
    print(k,tuple(t.shape),"mean %.4f std %.4f absmax %.3f nan %d"%(t.mean(),t.std(),t.abs().max(),torch.isnan(t).sum()))

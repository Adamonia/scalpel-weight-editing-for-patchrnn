import torch,numpy as np
torch.set_num_threads(1)
import model
m=model.load(); print(type(m))
x,y,names,t=model.diag()
print(type(x), getattr(x,'shape',None), names, t[:3] if t else t)
sd=torch.load('weights.pt',weights_only=False)
sd=sd if isinstance(sd,dict) else sd.state_dict()
for k,v in sd.items():
    if hasattr(v,'shape'):
        f=v.float(); print(k,tuple(v.shape),v.dtype,'mean %.4f std %.4f absmax %.3f'%(f.mean(),f.std() if f.numel()>1 else 0,f.abs().max()))
z=np.load('graph.npz',allow_pickle=True); print([(k,z[k].shape) for k in z.files])
l=model.forward(m,x); p=l.argmax(1).numpy(); y=np.array(y)
C=np.zeros((l.shape[1],)*2,int); np.add.at(C,(y,p),1); print(C,(p==y).mean()); print(l.mean(0),l.std(0))

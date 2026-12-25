import torch,numpy as np
from model import *
m=load()
for n,v in m.state_dict().items():
    if v.ndim==0: continue
    a=v.abs().flatten();mx=a.max()
    print(n,tuple(v.shape),"max",round(mx.item(),4),"n@max",int((a>=mx*0.9999).sum()),"zeros",int((a==0).sum()),"uniq",len(torch.unique(v)),v.numel(),"std",round(v.std().item(),4),"kurt",round((((v-v.mean())/v.std())**4).mean().item(),2))
for i in (3,6,9):
    W=m.f[i].weight;cin=W.norm(dim=(0,2));print(i,"incol",np.quantile(cin.detach().numpy(),[0,.1,.5,.9,1]).round(3),"argmin",cin.argsort()[:4].tolist(),"argmax",cin.argsort()[-4:].tolist())
    print(" per tap",W.norm(dim=(0,1)).detach().numpy().round(2))
print(" conv0 tap",m.f[0].weight.norm(dim=(0,1)).detach().numpy().round(2))
print(m.fc.weight.abs().max(1)[0], (m.fc.weight.mean(1)))

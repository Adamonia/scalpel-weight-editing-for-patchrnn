from model import *
import collections
sd=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)
print({str(v.dtype) for v in sd.values()})
g=collections.defaultdict(list)
for k,v in sd.items():
    v=v.float()
    print(k,tuple(v.shape),"std %.4g mean %.3g max %.4g"%(v.std(),v.mean(),v.abs().max()))
X,y,c,t=diag()
print(c[:10],t[:3] if t else None,X[:3])
m=load();O=forward(m,X);y=torch.tensor(y)
print("acc",(O.argmax(1)==y).float().mean().item(),torch.nn.functional.cross_entropy(O,y).item())

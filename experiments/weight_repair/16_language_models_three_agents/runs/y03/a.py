from model import *
W=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)
import collections
for k,v in W.items():
    v=v.float()
    print(k,tuple(v.shape),f"{v.std():.4f} {v.abs().max():.3f} {v.mean():.5f}")
X,y,names,txt=diag()
print(len(X),names[:20],txt[:5] if txt else None, collections.Counter(y).most_common(5))

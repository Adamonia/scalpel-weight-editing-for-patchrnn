import sys; sys.path.insert(0,'/home/claude/runs8/s40')
import torch, numpy as np
from model import load, diag
np.set_printoptions(linewidth=160,precision=2,suppress=True)
m=load(); x,y,_,_=diag(); xt=torch.from_numpy(np.asarray(x,dtype=np.float32))*5
with torch.no_grad():
    h=m.f(xt.unsqueeze(1)); f=h.mean(2)+h.max(2)[0]; lo=m.fc(f).numpy()
M=np.stack([lo[y==c].mean(0) for c in range(10)])
print('mean logit (rows=true class, cols=logit):'); print(M)
# centered by column mean
Mc = M - M.mean(0)
print('centered by column:'); print(Mc)
print('best column per true class', Mc.argmax(1))
# feature-space class means vs fc rows
W=m.fc.weight.detach().numpy()
F=np.stack([f.numpy()[y==c].mean(0) for c in range(10)])
C=F@W.T
print('feat-class-mean x fc^T argmax per class', C.argmax(1))

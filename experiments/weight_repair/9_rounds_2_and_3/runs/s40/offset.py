import sys; sys.path.insert(0,'/home/claude/runs8/s40')
import torch, numpy as np
from model import load, diag
np.set_printoptions(linewidth=160,precision=2,suppress=True)
m=load(); x,y,_,_=diag(); xt=torch.from_numpy(np.asarray(x,dtype=np.float32))*5
with torch.no_grad():
    h=m.f(xt.unsqueeze(1)); f=h.mean(2)+h.max(2)[0]; lo=m.fc(f).numpy()
off=lo.mean(0)
print('column offsets',off)
print('acc raw',(lo.argmax(1)==y).mean(),' acc after removing offsets',((lo-off).argmax(1)==y).mean())
# the offset per class in terms of W and feature means
W=m.fc.weight.detach().numpy(); fm=f.numpy().mean(0)
print('W@fmean', W@fm)
# how much of offset is shared: correlation of centered logits per-sample
print('pred hist after offset removal', np.bincount((lo-off).argmax(1),minlength=10))

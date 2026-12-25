import sys; sys.path.insert(0,'/home/claude/runs8/s23')
import torch, numpy as np
from model import load, diag
torch.set_num_threads(1)
m = load(); sd=m.state_dict(); x,y,_,_ = diag()
X = torch.from_numpy(np.asarray(x,dtype=np.float32))*5; y=np.asarray(y)
def acc():
    with torch.no_grad(): return (m(X).argmax(1).numpy()==y).mean()
base=acc()
# top-|w| single-entry ablation per tensor
for k in ['f.0.weight','f.3.weight','f.6.weight','f.9.weight','fc.weight']:
    W=sd[k]; f=W.flatten(); idx=f.abs().topk(3).indices
    out=[]
    for i in idx:
        old=f[i].item(); f[i]=0; out.append(round(acc()-base,3)); f[i]=old
    print(k,"top3 |w| zeroed -> acc delta",out)
# first-layer filter frequency content
W=sd['f.0.weight'][:,0,:].numpy()
F=np.abs(np.fft.rfft(W,n=256,axis=1))
hf=F[:,64:].sum(1)/F.sum(1)
print("f.0 high-freq energy fraction min/med/max", hf.min().round(3), np.median(hf).round(3), hf.max().round(3), "argmax", hf.argmax())
pk=F.argmax(1); print("f.0 peak freq bins", pk.tolist())

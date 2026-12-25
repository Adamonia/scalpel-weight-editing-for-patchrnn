import sys; sys.path.insert(0,'/home/claude/runs7/r28')
import torch, numpy as np
from model import load, forward, diag
m = load(); x,y,names,text = diag(); x=np.asarray(x); y=np.asarray(y)
sd=m.state_dict()
for n in ['f.0.weight','f.3.weight','f.6.weight','f.9.weight']:
    w=sd[n].reshape(sd[n].shape[0],-1); nr=w.norm(dim=1).numpy()
    z=(nr-nr.mean())/nr.std()
    print(n,"norm mean %.3f min %.3f max %.3f"%(nr.mean(),nr.min(),nr.max()),"outliers z>2.5:",np.where(np.abs(z)>2.5)[0].tolist(), np.round(nr[np.abs(z)>2.5],3))
    # per input-channel norm
    wi=sd[n].permute(1,0,2).reshape(sd[n].shape[1],-1).norm(dim=1).numpy()
    print("   in-ch norms min %.3f max %.3f, idx max %d"%(wi.min(),wi.max(),wi.argmax()))
# ablation of last-layer channels: pooled features -> fc
base=(forward(m,x)).argmax(1).numpy()
acts={}
m.f.register_forward_hook(lambda mo,i,o: acts.__setitem__('h',o.detach()))
with torch.no_grad(): forward(m,x)
h=acts['h']; W=sd['fc.weight'].numpy(); b=sd['fc.bias'].numpy()
pooled=(h.mean(2)+h.max(2)[0]).numpy()
print("fc-only acc",((pooled@W.T+b).argmax(1)==y).mean())
# per-class mean pooled channel pattern: which channels separate classes
res=[]
for c in range(128):
    p2=pooled.copy(); p2[:,c]=0
    lo=p2@W.T+b; res.append(((lo.argmax(1)==y).mean(), (lo.argmax(1)==6).mean()))
res=np.array(res)
o=np.argsort(-res[:,0])[:10]
print("top channels by acc when zeroed:",[(int(i),round(res[i,0],3),round(res[i,1],3)) for i in o])
print("fraction predicted 6 baseline",(pooled@W.T+b).argmax(1).__eq__(6).mean())

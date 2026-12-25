import sys; sys.path.insert(0,'/home/claude/runs11/t31')
import pickle, torch, numpy as np
from model import load, pack
d = pickle.load(open('/home/claude/runs11/t31/diag.pkl','rb'))
x,y,names,texts = d['x'],np.array(d['y']),d['class_names'],d['text']
m=load()
feats={}
m.out.register_forward_hook(lambda mod,i,o: feats.__setitem__('h',i[0].detach()))
with torch.no_grad(): L=m(pack(list(x))).numpy()
H=feats['h'].numpy(); W=m.out.weight.detach().numpy(); b=m.out.bias.detach().numpy()
sd=L.std(0); print('logit std all classes: median',round(float(np.median(sd)),2),'top',[(c,round(float(sd[c]),2)) for c in np.argsort(-sd)[:8]])
print('logit mean top', [(c,round(float(L.mean(0)[c]),2)) for c in np.argsort(-L.mean(0))[:6]])
Hc=H-H.mean(0)
for c in [137,161]:
    contrib=W[c][None,:]*Hc  # per sample per dim
    v=contrib.var(0)*1.0
    o=np.argsort(-v)
    print('class',c,'top var dims',[(int(k),round(float(v[k]),3),round(float(W[c,k]),3),round(float(H[:,k].mean()),2)) for k in o[:6]], 'total var', round(float(v.sum()),2))
# also distribution of H samples: norm
print('H norm median', np.median(np.linalg.norm(H,axis=1)), 'max', np.linalg.norm(H,axis=1).max())
print('H norm by true class 137/138/161/160', [round(float(np.linalg.norm(H[y==c],axis=1).mean()),2) for c in [137,138,161,160]])

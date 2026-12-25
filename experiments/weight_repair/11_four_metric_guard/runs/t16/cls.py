import sys; sys.path.insert(0,'/home/claude/runs11/t16')
import torch, numpy as np, pickle
sd=torch.load('/home/claude/runs11/t16/weights.pt',weights_only=True)
W=sd['classifier.weight'].float(); b=sd['classifier.bias'].float()
lg=np.load('/home/claude/runs11/t16/diag_logits.npy'); y=np.asarray(pickle.load(open('/home/claude/runs11/t16/diag.pkl','rb'))['y'])
rank=(lg> lg[np.arange(300),y][:,None]).sum(1)
rn=W.norm(dim=1).numpy(); bb=b.numpy()
pm=lg.mean(0)
bad=rank>=20
print('bad classes idx',sorted(y[bad].tolist()))
print('rownorm bad',rn[y[bad]].round(2))
print('rownorm good mean',rn[y[~bad]].mean().round(3),'bias bad',bb[y[bad]].round(2))
print('bias good mean',bb[y[~bad]].mean().round(3))
print('mean logit bad',lg[np.arange(300),y][bad].round(2))
print('overall logit mean per class: top predicted',np.argsort(-pm)[:5], pm[np.argsort(-pm)[:5]].round(2),'lowest',np.argsort(pm)[:5],pm[np.argsort(pm)[:5]].round(2))
# check classifier row norms vs class index for cumulative patterns
print('rownorm by index blocks', [round(float(rn[i:i+100].mean()),3) for i in range(0,1000,100)])
print('bias by index blocks', [round(float(bb[i:i+100].mean()),3) for i in range(0,1000,100)])

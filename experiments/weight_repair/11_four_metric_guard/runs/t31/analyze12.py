import sys; sys.path.insert(0,'/home/claude/runs11/t31')
import pickle, torch, numpy as np
from model import load, pack
d = pickle.load(open('/home/claude/runs11/t31/diag.pkl','rb'))
x,y,names,texts = d['x'],np.array(d['y']),d['class_names'],d['text']
m=load()
feats={}
m.out.register_forward_hook(lambda mod,i,o: feats.__setitem__('h',i[0].detach()))
with torch.no_grad(): L=m(pack(list(x))).numpy()
H=feats['h'].numpy()
W=m.out.weight.detach().numpy()
U,S,Vt=np.linalg.svd(W,full_matrices=False)
u=U[:,0]; v=Vt[0]; s=S[0]
print('s0',s,'s1',S[1])
print('u top classes', [(int(c),round(float(u[c]),3)) for c in np.argsort(-np.abs(u))[:10]])
print('u[137],u[161],u[138],u[160]', u[[137,161,138,160]].round(3))
hm=H.mean(0); print('cos(v, H mean)', float(v@hm/np.linalg.norm(hm)), 'hm norm', np.linalg.norm(hm))
print('H proj on v: mean', float((H@v).mean()), 'std', float((H@v).std()))
r1=s*np.outer(u,v); print('rank1 term row norms top', [(int(c),round(float(np.linalg.norm(r1[c])),3)) for c in np.argsort(-np.linalg.norm(r1,axis=1))[:6]])
rest=W-r1
Lr=H@rest.T+m.out.bias.detach().numpy()
print('acc with rank1 removed', (Lr.argmax(1)==y).mean(), 'orig', (L.argmax(1)==y).mean())
pc=np.bincount(Lr.argmax(1),minlength=193); print('pred counts 137,161 after removal', pc[137], pc[161])
print('u sign of 137/161 relative', 'corr of u with row norms', np.corrcoef(u, np.linalg.norm(W,axis=1))[0,1])

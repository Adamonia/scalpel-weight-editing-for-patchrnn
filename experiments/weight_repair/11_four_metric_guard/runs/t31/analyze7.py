import sys; sys.path.insert(0,'/home/claude/runs11/t31')
import pickle, torch, numpy as np
from model import load, pack
d = pickle.load(open('/home/claude/runs11/t31/diag.pkl','rb'))
x,y,names,texts = d['x'],np.array(d['y']),d['class_names'],d['text']
m=load()
with torch.no_grad(): L=m(pack(list(x))).numpy()
p=L.argmax(1)
for c in list(range(134,141))+list(range(158,164))+[40,41,42]:
    idx=np.where(y==c)[0]; print(c, names[c], 'n',len(idx),'recall',round(float((p[idx]==c).mean()),2) if len(idx) else None, 'predicted-as', np.bincount(p[idx],minlength=193).argsort()[-2:][::-1] if len(idx) else '')
rec=np.array([(p[y==c]==c).mean() if (y==c).any() else np.nan for c in range(193)])
print('classes with recall 0:', [c for c in range(193) if (y==c).any() and rec[c]==0])
print('n classes in diag', len(set(y)))

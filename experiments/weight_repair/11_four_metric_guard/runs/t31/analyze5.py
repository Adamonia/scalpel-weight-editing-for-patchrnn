import sys; sys.path.insert(0,'/home/claude/runs11/t31')
import pickle, torch, numpy as np
from model import load, forward
d = pickle.load(open('/home/claude/runs11/t31/diag.pkl','rb'))
x,y,names,texts = d['x'],np.array(d['y']),d['class_names'],d['text']
m=load()
with torch.no_grad(): p=forward(m,x).argmax(1).numpy()
for c in [138,137,160,161,42,41]:
    idx=np.where(y==c)[0]
    print('== class',c,names[c])
    for i in idx[:6]: print('  pred',p[i],'|',texts[i])

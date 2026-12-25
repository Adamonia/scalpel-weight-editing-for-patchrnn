import sys; sys.path.insert(0,'/home/claude/runs7/r11')
import torch, numpy as np, copy
from model import load, forward, diag, FEATURES
m=load(); sd=m.state_dict()
x,y,names,_=diag(); x=np.asarray(x); y=np.asarray(y)
def acc(model):
    with torch.no_grad(): p=forward(model,x).argmax(1).numpy()
    return round((p==y).mean(),4), [round((p[y==c]==c).mean(),3) for c in range(3)]
for n in sd:
    if 'bias' in n: continue
    w=sd[n].float(); a=w.abs(); z=(a-a.mean())/a.std()
    v,i=torch.topk(a.flatten(),5)
    print(n, "top |w| sigma", [round(float(q),1) for q in z.flatten()[i]], "vals", [round(float(q),3) for q in w.flatten()[i]], "idx", [divmod(int(k),w.shape[1]) for k in i])
# test zeroing the top 3 entries of own.0 and nb.0
for n in ['own.0.weight','nb.0.weight','own.1.weight','nb.1.weight']:
    w=sd[n].float(); a=w.abs(); _,i=torch.topk(a.flatten(),3)
    mm=copy.deepcopy(m); t=dict(mm.named_parameters())[n]
    for k in i:
        r,c=divmod(int(k),w.shape[1]); t.data[r,c]=0
    print("zero top3", n, acc(mm))

import sys; sys.path.insert(0,'~/nets8/r23')
import numpy as np, torch
import model as M
from model import load, diag, forward
m=load(); x,y,names,texts=diag(); y=np.array(y)
def auc_acc(L):
    d=L[:,1]-L[:,0]; P=y==1; N=~P
    o=np.argsort(d); r=np.empty(len(d)); r[o]=np.arange(len(d))
    return round((r[P].sum()-P.sum()*(P.sum()-1)/2)/(P.sum()*N.sum()),3), round(((d>0)==y).mean(),3), round(float(d[y==1].mean()-d[y==0].mean()),2)
print("base", auc_acc(np.load('base_logits.npy')), flush=True)
import types
orig={}
for li,l in enumerate(m.layers):
    for part in ['ffn','attn']:
        saved={}
        if part=='ffn': saved['down']=l.down.weight.data.clone(); saved['db']=l.down.bias.data.clone(); l.down.weight.data.zero_(); l.down.bias.data.zero_()
        else: saved['o']=l.o.weight.data.clone(); saved['ob']=l.o.bias.data.clone(); l.o.weight.data.zero_(); l.o.bias.data.zero_()
        L=forward(m,x).numpy()
        print("skip",part,"layer",li, auc_acc(L), flush=True)
        if part=='ffn': l.down.weight.data.copy_(saved['down']); l.down.bias.data.copy_(saved['db'])
        else: l.o.weight.data.copy_(saved['o']); l.o.bias.data.copy_(saved['ob'])

import sys; sys.path.insert(0,'/home/claude/runs11/t16')
import torch, numpy as np
d=np.load('/home/claude/runs11/t16/diag_logits.npy'); lg=d
import pickle
dd=pickle.load(open('/home/claude/runs11/t16/diag.pkl','rb')); y=np.asarray(dd['y'])
p=lg.argmax(1)
print('pairs (y->p) wrong:', [(int(a),int(b)) for a,b in zip(y,p) if a!=b][:40])
rank=(lg> lg[np.arange(300),y][:,None]).sum(1)
print('rank of true class: median',np.median(rank),'hist',np.bincount(np.minimum(rank,20)))
print('diff p-y mod stats', np.bincount(((p-y)%1000)//50, minlength=20))
print('true-class logit mean by index block', [round(float(lg[np.arange(300),y][(y>=i)&(y<i+100)].mean()),2) for i in (0,100,200)] )

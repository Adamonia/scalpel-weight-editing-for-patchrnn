import sys; sys.path.insert(0,'/home/claude/runs8/s04')
import torch, numpy as np
from model import load, diag
m = load(); x,y,names,text = diag(); Xn=np.asarray(x,dtype=np.float32); y=np.asarray(y)
cols=[l.split(' ',1)[1].strip() for l in open('/home/claude/runs8/s04/columns.txt')]
W1=m.l1.weight.data.numpy()
cn=np.linalg.norm(W1,axis=0)
print("l1 col norms (median %.3f)" % np.median(cn))
for j in np.argsort(cn)[:6].tolist()+np.argsort(-cn)[:6].tolist(): print(j,cols[j],round(float(cn[j]),3), "xstd",round(float(Xn[:,j].std()),3), "corr y", round(float(np.corrcoef(Xn[:,j],y)[0,1]) if Xn[:,j].std()>0 else 0,3))
print("duration col 51 stats: mean %.3f std %.3f min %.3f max %.3f" % (Xn[:,51].mean(),Xn[:,51].std(),Xn[:,51].min(),Xn[:,51].max()))
print("duration by class mean", Xn[y==0,51].mean(), Xn[y==1,51].mean())
print("W1 col 51 values", np.round(W1[:,51][:12],3))
print("row norm l1 median", np.median(np.linalg.norm(W1,axis=1)), "min", np.linalg.norm(W1,axis=1).min())

import sys,torch,numpy as np
sys.path.insert(0,'/home/claude/runs8/s19')
import model as M
m=M.load(); x,y,names,text=M.diag(); x=np.asarray(x,dtype=np.float32).reshape(300,-1); y=np.asarray(y)
for i,l in enumerate(m.l):
    W=l.weight.detach().numpy().astype(np.float64)
    s=np.linalg.svd(W,compute_uv=False)
    print(i,'sv top5',np.round(s[:5],2),'median',round(np.median(s),3),'min',round(s[-1],4),'ratio s1/s2',round(s[0]/s[1],2))
# input layer: per-position weight energy vs input energy
W0=m.l[0].weight.detach().numpy().reshape(512,32,33)
en=np.sqrt((W0**2).sum(0))
print('W0 per-freq (row) mean norm',np.round(en.mean(1),3))
print('W0 per-time (col) mean norm',np.round(en.mean(0),3))
xs=x.reshape(300,32,33); print('input per-freq std',np.round(xs.std(axis=(0,2)),2))
print('input per-time std',np.round(xs.std(axis=(0,1)),2))

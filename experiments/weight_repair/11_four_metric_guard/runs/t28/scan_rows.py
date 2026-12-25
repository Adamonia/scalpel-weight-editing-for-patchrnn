import sys,time;sys.path.insert(0,'/home/claude/runs11/t28')
import model as M, torch, numpy as np
torch.set_num_threads(1)
m=M.load(); F=M.FEATURES; E=M.EDGES
x_idx,y,_,_=M.diag(); y=np.asarray(y); xi=np.asarray(x_idx)
sd=m.state_dict()
def acc():
    with torch.no_grad(): return float((M.forward(m,xi).argmax(1).numpy()==y).mean())
base=acc(); print('base',base)
t=time.time(); res=[]
for n in ['own.0.weight','nb.0.weight','own.1.weight','nb.1.weight','own.2.weight','nb.2.weight']:
    W=sd[n]; orig=W.clone()
    for r in range(W.shape[0]):
        for f in [-1.0, 3.0]:
            with torch.no_grad(): W[r]=orig[r]*f
            res.append((n,r,f,acc()))
        with torch.no_grad(): W[r]=orig[r]
print('time',round(time.time()-t,1))
res.sort(key=lambda r:-r[3]); print('best', res[:10]); print('worst', sorted(res,key=lambda r:r[3])[:6])

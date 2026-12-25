import sys,torch,numpy as np
sys.path.insert(0,'/home/claude/runs8/s19')
import model as M
m=M.load(); x,y,names,text=M.diag(); x=torch.from_numpy(np.asarray(x,dtype=np.float32).reshape(len(x),-1)); y=np.asarray(y)
def run(layers_mod=None):
    with torch.no_grad():
        t=x
        for i,l in enumerate(m.l[:-1]):
            t=torch.relu(l(t))
            if layers_mod and i in layers_mod: t=layers_mod[i](t)
        return m.l[-1](t).numpy()
base=run(); p0=base.argmax(1); print('base',(p0==y).mean())
res={}
for i in range(8):
    best=[]
    for u in range(512):
        def f(t,u=u): t=t.clone(); t[:,u]=0; return t
        p=run({i:f}).argmax(1); best.append(((p==y).mean(),u))
    best.sort(reverse=True)
    print('layer',i,'top ablations (acc,unit):',[(round(a,3),u) for a,u in best[:5]],'worst',[(round(a,3),u) for a,u in best[-3:]])

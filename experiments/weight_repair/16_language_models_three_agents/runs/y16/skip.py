import sys; sys.path.insert(0,'/home/claude/runs14/y16')
import torch, numpy as np
import model as M
m=M.load(); x,y,names,text=M.diag(); y=np.array(y)
orig=[l.forward for l in m.layers]
res=[]
for L in range(12):
    m.layers[L].forward=(lambda l: (lambda x,mask: x))(m.layers[L])
    p=M.forward(m,x).argmax(1).numpy()
    res.append((L,round((p==y).mean(),3)))
    print("skip layer",L,(p==y).mean(),flush=True)
    m.layers[L].forward=orig[L]
print(res)

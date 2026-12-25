import sys; sys.path.insert(0,'/home/claude/runs11/t16')
import torch, numpy as np
import model as M
torch.set_num_threads(1)
m=M.load(); x,y,names,text=M.diag(); x=np.asarray(x); y=np.asarray(y)
M.stored=lambda w,bits=7: w
mf=M.load()
with torch.no_grad():
    lg=torch.cat([M.forward(mf,x[i:i+50]) for i in range(0,300,50)])
p=lg.argmax(1).numpy(); print('float-weight acc',(p==y).mean(),flush=True)

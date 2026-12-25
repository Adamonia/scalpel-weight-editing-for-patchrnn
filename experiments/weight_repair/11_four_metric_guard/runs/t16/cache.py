import sys; sys.path.insert(0,'/home/claude/runs11/t16')
import torch, numpy as np
import model as M
torch.set_num_threads(1)
m=M.load(); x,y,names,text=M.diag(); x=np.asarray(x)
cache={}
m.blocks[6][0].register_forward_hook(lambda mod,i,o: cache.__setitem__('b6',[]) or cache['b6'].append(o.detach()))
outs=[]
with torch.no_grad():
    for i in range(0,300,20):
        cache['b6']=[]; M.forward(m,x[i:i+20]); outs.append(cache['b6'][0])
B6=torch.cat(outs); print(B6.shape)
torch.save({'b6':B6,'y':torch.from_numpy(y)},'/home/claude/runs11/t16/b6cache.pt')

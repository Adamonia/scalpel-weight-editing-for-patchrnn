import sys,time; sys.path.insert(0,'/home/claude/runs8/s05')
import torch, numpy as np, model as M
torch.set_num_threads(1)
x,y,cn,t=M.diag(); y=np.asarray(y)
print("img stats", x.dtype, x.min(), x.max(), x.mean(), x[...,0].mean(), x[...,1].mean(), x[...,2].mean())
def acc(m,xx):
    with torch.no_grad(): lg=torch.cat([M.forward(m,xx[i:i+50]) for i in range(0,300,50)])
    return (lg.argmax(1).numpy()==y).mean()
m=M.load()
print("base", acc(m,x))
print("bgr input", acc(m,np.ascontiguousarray(x[...,::-1])))
sd=m.state_dict(); sd['conv_stem.weight']=sd['conv_stem.weight'].flip(1)
m.load_state_dict(sd); print("stem channel flipped", acc(m,x))

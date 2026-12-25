import sys; sys.path.insert(0,'/home/claude/runs8/s05')
import torch, numpy as np, model as M
torch.set_num_threads(1)
x,y,cn,t=M.diag(); y=np.asarray(y); xs=x[:100]; ys=y[:100]
def acc(m):
    with torch.no_grad(): lg=torch.cat([M.forward(m,xs[i:i+50]) for i in range(0,100,50)])
    return round((lg.argmax(1).numpy()==ys).mean(),3)
m=M.load()
print("quantized", acc(m), flush=True)
M.stored=lambda w,bits=6: w
print("float (no quant)", acc(m), flush=True)

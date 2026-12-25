import sys; sys.path.insert(0,'/home/claude/runs8/s05')
import torch, numpy as np, model as M
torch.set_num_threads(1)
x,y,cn,t=M.diag(); y=np.asarray(y); xs=x[:100]; ys=y[:100]
def acc(m):
    with torch.no_grad(): lg=M.forward(m,xs)
    return round((lg.argmax(1).numpy()==ys).mean(),3)
def pc(w,bits=6):
    n=w.shape[0]; f=w.reshape(n,-1); lo=f.min(1).values.clamp(max=0); hi=f.max(1).values.clamp(min=0)
    s=((hi-lo)/(2**bits-1)).clamp(min=1e-12)[:,None]; z=torch.round(-lo[:,None]/s)
    q=(torch.clamp(torch.round(f/s)+z,0,2**bits-1)-z)*s; return q.reshape(w.shape)
m=M.load()
M.stored=pc; print("per-channel all layers", acc(m), flush=True)
M.stored=lambda w,bits=6: w

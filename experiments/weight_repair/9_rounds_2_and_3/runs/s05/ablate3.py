import sys,time; sys.path.insert(0,'/home/claude/runs8/s05')
import torch, numpy as np, model as M
torch.set_num_threads(1)
x,y,cn,t=M.diag(); y=np.asarray(y); xs=x[:100]; ys=y[:100]
def acc(m):
    with torch.no_grad(): lg=torch.cat([M.forward(m,xs[i:i+50]) for i in range(0,100,50)])
    return round((lg.argmax(1).numpy()==ys).mean(),3), round(float(lg.std()),2)
m=M.load()
pre=[]
m.conv_head.register_forward_hook(lambda mod,i,o: pre.append(o.detach()))
with torch.no_grad(): M.forward(m,xs[:20])
P=pre[0]; mu=P.mean(dim=(0,2,3)); print("head pre mean per-ch: median",mu.median().item(),"frac ch mean<0",(mu<0).float().mean().item(), "frac pos", (P>0).float().mean().item(), "frac>6",(P>6).float().mean().item())
print("sorted head channel means quantiles", torch.quantile(mu,torch.tensor([0.05,0.25,0.5,0.75,0.95])).tolist())
print("base", acc(m), flush=True)
sd=m.state_dict(); b0=sd['conv_head.bias'].clone()
for k in [2.0, 4.75]:
    sd['conv_head.bias']=b0+k; m.load_state_dict(sd); print("head bias +",k, acc(m), flush=True)
sd['conv_head.bias']=b0; m.load_state_dict(sd)

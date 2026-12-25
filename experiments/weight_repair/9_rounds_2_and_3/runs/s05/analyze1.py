import sys; sys.path.insert(0,'/home/claude/runs8/s05')
import torch, numpy as np, model as M
m=M.load(); x,y,cn,t=M.diag()
print(type(x), np.shape(x), np.shape(y), len(cn))
with torch.no_grad():
    out=[]
    for i in range(0,len(x),50): out.append(M.forward(m,x[i:i+50]))
    lg=torch.cat(out)
pred=lg.argmax(1).numpy(); y=np.asarray(y)
print("acc",(pred==y).mean())
# per-class counts of predicted
cnt=np.bincount(pred,minlength=1000); print("distinct preds",(cnt>0).sum(),"max pred count",cnt.max(), cnt.argmax())
print("label dist distinct",len(np.unique(y)))
# weight stats
sd=m.state_dict()
for k,v in sd.items():
    if v.dtype.is_floating_point and v.numel()>0:
        print(f"{k:55s} {str(tuple(v.shape)):22s} mean {v.float().mean():.4f} std {v.float().std():.4f} absmax {v.float().abs().max():.3f} zeros {(v==0).float().mean():.3f}")

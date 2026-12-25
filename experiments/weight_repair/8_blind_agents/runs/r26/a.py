from model import *
import torch
torch.set_grad_enabled(False)
m=load();x,y,c,t=diag()
acc=(torch.cat([forward(m,x[i:i+50]) for i in range(0,300,50)]).argmax(1).numpy()==np.asarray(y)).mean()
print("acc",acc)
sd=m.state_dict()
for n,v in sd.items():
    if v.dim()>1:
        q=stored(v); s=(v.max().clamp(min=0)-v.min().clamp(max=0))/63
        f=v.flatten(1); nz=f.norm(dim=1); 
        print(n,tuple(v.shape),"s=%.4g min=%.3g max=%.3g maxrow=%.3g med=%.3g zero=%d offgrid=%.3g"%(s,v.min(),v.max(),nz.max(),nz.median(),(nz<1e-6).sum(),(q-v).abs().max()/s))
    else:
        print(n,tuple(v.shape),"b min=%.3g max=%.3g med=%.3g"%(v.min(),v.max(),v.median()))

import torch,numpy as np
torch.set_num_threads(1)
sd=torch.load("weights.pt",weights_only=True,mmap=True)
print({str(v.dtype) for v in sd.values()})
for k,v in sd.items():
    v=v.float()
    if v.ndim==2:
        a=v.abs();mx=a.max();s=mx/15;q=torch.round(v/s)*s
        rn=v.norm(dim=1);cn=v.norm(dim=0);t=a.flatten().topk(6).values
        print(k.replace("lm.layers.",""),tuple(v.shape),"std%.4f max/std%.1f relerr%.3f zero%.2f rowmax/med%.1f colmax/med%.1f"%(v.std(),mx/v.std(),(q-v).norm()/v.norm(),(q==0).float().mean(),rn.max()/rn.median(),cn.max()/cn.median()),"top",[round(float(x),2) for x in t])
    else: print(k.replace("lm.layers.",""),tuple(v.shape),"mean%.3f std%.3f min%.3f max%.3f"%(v.mean(),v.std(),v.min(),v.max()))

import torch,numpy as np
torch.set_num_threads(1)
sd={k:v.float() for k,v in torch.load("weights.pt",weights_only=True,mmap=True).items()}
for k in ["layers.0.norm1.weight","layers.5.norm1.weight","norm.weight","layers.5.norm2.weight","layers.3.q.bias"]:
    print(k,np.round(np.quantile(sd[k].numpy(),[0,.05,.25,.5,.75,.95,1]),3))
for L in [0,3,5,8,11]:
  for n in ["q","v","o","up","down"]:
    k=f"layers.{L}.{n}.weight";w=sd[k];a=w.abs()
    top=a.flatten().topk(8);r,c=top.indices//w.shape[1],top.indices%w.shape[1]
    print(k,[(int(i),int(j),round(float(w[i,j]),2)) for i,j in zip(r,c)])
    f=(w/(a.max()/15));print("   griddist",round((f-f.round()).abs().mean().item(),3),"sorted top",np.round(a.flatten().topk(30).values.numpy()[[0,1,3,9,29]],3))

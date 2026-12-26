import torch,numpy as np
w=torch.load("weights.pt",weights_only=True,mmap=True)
for i in range(12):
    p=f"layers.{i}."
    for n in "qkvo":
        W=w[p+n+".weight"]
        h=W.reshape(12,64,768).norm(dim=(1,2)) if n!="o" else W.reshape(768,12,64).norm(dim=(0,2))
        print(i,n,np.round((h/h.median()).numpy(),2).tolist(),round(float(h.median()),2))
    for n in ["up","down"]:
        W=w[p+n+".weight"];s=torch.linalg.svdvals(W) if n=="up" else torch.linalg.svdvals(W.T)
        b=w[p+n+".bias"]
        print(i,n,"sv",[round(float(x),2) for x in s[[0,1,5,50,300,700]]],"fracpos",round(float((W>0).float().mean()),3))

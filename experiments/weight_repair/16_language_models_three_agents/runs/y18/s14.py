import torch,numpy as np
torch.set_num_threads(1)
m=torch.load("weights.pt",weights_only=True,mmap=True)
for k,v in m.items():
    if v.ndim==2 and k.startswith("layers"):
        v=v.float();G=v@v.T if v.shape[0]<=v.shape[1] else v.T@v
        e=torch.linalg.eigvalsh(G).flip(0).clamp(min=0).sqrt()
        a=v.flatten()/v.std();h=[round(float((a.abs()<t).float().mean()),3) for t in (0.1,0.5,1,2)]
        print(k[7:-7],"s1/s2 %.2f s2/s3 %.2f s1/s10 %.1f"%(e[0]/e[1],e[1]/e[2],e[0]/e[9]),h,"kurt %.1f"%float((a**4).mean()))

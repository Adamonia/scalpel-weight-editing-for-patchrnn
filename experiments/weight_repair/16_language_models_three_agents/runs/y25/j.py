import torch,numpy as np,model,torch.nn as nn
exec(open("f.py").read().split('for k in')[0])
setr(lambda n:False)
i=[X[1]];print(len(i[0]),i[0])
for l in [3,12,13,14]:
    lay=m.lm.layers[l]
    for nm,mod in [("out",lay),("attn",lay.self_attn),("mlp",lay.mlp)]:
        def f(mod_,inp,out,k=(l,nm)):
            o=out[0] if isinstance(out,tuple) else out
            print(k,[int(v) for v in o[0,:,87]])
        mod.register_forward_hook(f)
with torch.no_grad(): model.run(m,i)
for l in [3,12,13,14]:
    for n,p in m.lm.layers[l].named_parameters():
        if p.dim()==2:
            a=p[87] if p.shape[0]==960 else p[:,87]
            print(l,n,"ch87 norm %.2f med %.2f"%(a.norm(),p.norm(dim=1 if p.shape[0]==960 else 0).median()))
        else: print(l,n,p[87].item(),p.median().item())

import torch,numpy as np
torch.set_num_threads(1)
w=torch.load('weights.pt',map_location='cpu',weights_only=False)
w=w if isinstance(w,dict) else w.state_dict()
for k,v in w.items():
    if hasattr(v,'shape'): print(k,tuple(v.shape),v.dtype,'mean %.4g std %.4g max %.4g'%(v.float().mean(),v.float().std() if v.numel()>1 else 0,v.float().abs().max()))
    else: print(k,v)
z=np.load('graph.npz',allow_pickle=True)
for k in z.files: print(k,z[k].shape,z[k].dtype)

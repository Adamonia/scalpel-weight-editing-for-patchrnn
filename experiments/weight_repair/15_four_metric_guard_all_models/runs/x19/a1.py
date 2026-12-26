import torch
torch.set_num_threads(1)
w=torch.load('weights.pt',map_location='cpu')
w=w.get('state_dict',w) if isinstance(w,dict) else w
for k,v in w.items():
    f=v.float()
    s=f"{k} {tuple(v.shape)} {v.dtype} mean{f.mean():.4f} std{f.std():.4f} max{f.abs().max():.3f}"
    if f.dim()>=2:
        r=f.flatten(1).norm(dim=1);c=f.transpose(0,1).flatten(1).norm(dim=1)
        s+=f" row[{r.min():.3f} {r.median():.3f} {r.max():.3f}@{r.argmax()}] col[{c.min():.3f} {c.median():.3f} {c.max():.3f}@{c.argmax()}]"
    print(s)

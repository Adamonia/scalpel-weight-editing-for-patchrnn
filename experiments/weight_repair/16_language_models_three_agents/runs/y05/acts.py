import sys; sys.path.insert(0,"/home/claude/runs14/y05")
import torch, numpy as np, model as M
torch.set_num_threads(1)
m = M.load()
X,y,names,texts = M.diag()
# subset of 120 samples for speed
idx=list(range(0,300,3))
Xs=[X[i] for i in idx]
H={}
def hook(name):
    def f(mod,inp,out): H.setdefault(name,[]).append(out.detach())
    return f
m.norm.register_forward_hook(hook("emb"))
for i,l in enumerate(m.layers): l.register_forward_hook(hook(f"L{i}"))
with torch.no_grad(): M.forward(m,Xs,bs=40)
for k,v in H.items():
    # v: list of batch outputs; compute stats per token (valid tokens only)
    norms=[];cls=[]
    for batch in v:
        n=batch.norm(dim=-1)
        norms.append(n.reshape(-1)[:].numpy())
    nn_=np.concatenate(norms)
    print(k,"token-norm mean",nn_.mean().round(2),"max",nn_.max().round(1), "std", nn_.std().round(2))

import torch, numpy as np, sys
sys.path.insert(0,'/home/claude/runs14/y11')
import model as M
X,y,names,texts = M.diag(); y=np.array(y)
sub=list(range(0,300,2)); Xs=[X[i] for i in sub]; ys=y[sub]
sdict={k:v.float() for k,v in torch.load(M.HERE+"weights.pt",weights_only=True,mmap=True).items()}
f=M.Net(50265,193); f.load_state_dict(sdict); f.eval()
q=M.load()
with torch.no_grad():
    lf=M.forward(f,Xs).numpy(); lq=M.forward(q,Xs).numpy()
print("float acc",(lf.argmax(1)==ys).mean(),"quant acc",(lq.argmax(1)==ys).mean())
print("float pred top",np.bincount(lf.argmax(1),minlength=193).argsort()[-3:])
# row outliers
W=sdict['layers.0.o.weight']; rn=W.norm(dim=1); r=rn.argmax().item(); print("L0.o row",r,rn[r].item(),"median",rn.median().item())
W=sdict['layers.11.down.weight']; rn2=W.norm(dim=1); r2=rn2.argmax().item(); print("L11.down row",r2,rn2[r2].item(),"median",rn2.median().item())

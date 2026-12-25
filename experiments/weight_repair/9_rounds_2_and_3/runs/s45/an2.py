import sys; sys.path.insert(0,'/home/claude/runs8/s45')
import torch, numpy as np, model as M
m=M.load(); x,y,names,text=M.diag(); y=np.asarray(y)
W=m.fc.weight.detach(); b=m.fc.bias.detach()
print("fc row norms",W.norm(dim=1).numpy().round(2)); print("fc bias",b.numpy().round(3))
feats={}
h=m.body.register_forward_hook(lambda mod,i,o: feats.__setitem__('f',o))
with torch.no_grad(): lo=M.forward(m,x)
f=feats['f'].mean((2,3)).numpy()  # 64-d pooled
print("feat mean",f.mean(0).round(2)); print("feat std",f.std(0).round(2))
print("dead chans",np.where(f.std(0)<1e-4)[0].tolist(), "zero-mean chans", np.where(f.mean(0)<0.01)[0].tolist())
# class means of features
cm=np.stack([f[y==c].mean(0) for c in range(10)])
np.set_printoptions(linewidth=200)
print("class-mean feat (rows classes, first 16 chans)"); print(cm[:,:16].round(1))
# logit means per class
L=lo.numpy(); print("mean logits by true class"); print(np.stack([L[y==c].mean(0) for c in range(10)]).round(1))
# compare fc weights projection on class means
print("W@cm^T argmax", (cm@W.numpy().T).argmax(1))

import torch,numpy as np,model as M
X,y,c,t=M.diag();y=np.array(y);O=torch.load("logits.pt");w=torch.load("weights.pt",weights_only=True,mmap=True)["out.weight"].float().norm(dim=1)
lo=(w<.785).numpy();p=O.argmax(1).numpy();e=p!=y
print(lo.sum(),w[lo].median(),w[~lo].median(),O[:,lo].mean(),O[:,~lo].mean(),(~e)[lo[y]].mean(),(~e)[~lo[y]].mean(),(~lo[p[e]]).mean())

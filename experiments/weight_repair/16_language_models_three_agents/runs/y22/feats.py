import sys
sys.path.insert(0,"/home/claude/runs14/y22")
import torch,numpy as np
import model as M
def get_feats(m,X):
    """Return pooled features (input of m.out) in original sample order, and logits."""
    f=[]
    h=m.out.register_forward_hook(lambda mod,i,o: f.append(i[0].detach()))
    lo=M.forward(m,X); h.remove()
    Fs=torch.cat(f)
    q=sorted(range(len(X)),key=lambda i:len(X[i]))
    F=torch.zeros_like(Fs)
    F[torch.tensor(q)]=Fs
    return F,lo

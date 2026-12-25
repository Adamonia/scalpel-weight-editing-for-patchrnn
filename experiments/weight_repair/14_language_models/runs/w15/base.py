import torch,numpy as np,time
import model as M
from sklearn.metrics import balanced_accuracy_score,f1_score,matthews_corrcoef
X,Y,C,T=M.diag();Y=np.array(Y)
def load():                     # same as M.load but copies one tensor at a time (memory)
    m=M.make();sd=dict(m.named_parameters());d=torch.load("weights.pt",weights_only=True,mmap=True)
    with torch.no_grad():
        for k,p in sd.items(): p.copy_(d[k])
    return m.eval().requires_grad_(False)
def met(L):
    p=L.argmax(1).numpy();return [round(float(v),4) for v in((p==Y).mean(),balanced_accuracy_score(Y,p),f1_score(Y,p,average="macro"),matthews_corrcoef(Y,p))]
def feats(m,bs=25):             # logits and pooled final-norm output
    H=[];h=m.out.register_forward_pre_hook(lambda _,a:H.append(a[0]));L=M.forward(m,X,bs);h.remove()
    q=sorted(range(len(X)),key=lambda i:len(X[i]));P=torch.zeros(len(X),896);P[q]=torch.cat(H);return L,P

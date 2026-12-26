import sys; sys.path.insert(0,"/home/claude/runs14/y17")
import torch, numpy as np, model as M
from sklearn.metrics import accuracy_score, matthews_corrcoef, f1_score
m=M.load(); x,y,names,text=M.diag(); yt=np.array(y)
def ev(tag):
    with torch.no_grad(): p=M.forward(m,x).argmax(1).numpy()
    print(tag, "acc %.4f mcc %.4f f1 %.4f"%(accuracy_score(yt,p), matthews_corrcoef(yt,p), f1_score(yt,p,average="macro")), flush=True)
ev("base")
orig={}
for L,h in [(1,2),(0,11),(0,9),(1,9)]:
    l=m.layers[L]; W=l.o.weight.data
    saved=W[:,h*64:(h+1)*64].clone(); W[:,h*64:(h+1)*64]=0
    ev(f"ablate L{L}h{h} (o-cols zeroed)")
    W[:,h*64:(h+1)*64]=saved

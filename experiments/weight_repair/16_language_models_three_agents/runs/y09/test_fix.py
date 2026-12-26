import sys; sys.path.insert(0,'/home/claude/runs14/y09')
import numpy as np, torch
import model as M
from sklearn.metrics import f1_score, matthews_corrcoef, balanced_accuracy_score
m=M.load()
x,y,names,text=M.diag(); y=np.array(y)
def ev(tag):
    p=M.forward(m,x).argmax(1).numpy()
    print(tag, "acc", round((p==y).mean(),4), "bal", round(balanced_accuracy_score(y,p),4), "F1", round(f1_score(y,p,average='macro'),4), "MCC", round(matthews_corrcoef(y,p),4), flush=True)
W=m.layers[11].down.weight
orig=W.detach().clone()
ev("baseline")
with torch.no_grad():
    W[[494,588]]=orig[[588,494]]
ev("swap rows 494<->588")
with torch.no_grad():
    W.copy_(orig); W[494]=orig[494]*0.0
    W[588]=orig[588]*0+orig[588]
ev("zero row 494 only")
with torch.no_grad():
    W.copy_(orig)
    W[494]=orig[494]*(6.6/13.93)
ev("scale row494 to L10 norm")

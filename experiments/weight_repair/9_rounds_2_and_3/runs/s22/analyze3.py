import sys; sys.path.insert(0,'/home/claude/runs8/s22')
import torch, numpy as np, collections
from model import load, forward, diag
m = load(); x,y,names,text = diag(); y=np.array(y)
with torch.no_grad(): lg = forward(m, x)
p = lg.argmax(1).numpy()
print("names 137,160,116,166:", [names[i] for i in [137,160,116,166]])
for i in range(40):
    print(names[y[i]], "|", names[p[i]], "|", (text[i] if text else "")[:70], "|", "OK" if p[i]==y[i] else "X")
# frequency of predicted classes that are wrong
wrong = p!=y
print("n wrong", wrong.sum())
print("wrong pred counts", collections.Counter(p[wrong]).most_common(6))

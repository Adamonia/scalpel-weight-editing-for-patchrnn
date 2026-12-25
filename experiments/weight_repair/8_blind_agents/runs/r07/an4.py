import sys; sys.path.insert(0,'/home/claude/runs7/r07')
import torch, numpy as np
from model import load, forward, diag
from collections import Counter
m=load(); x,y,names,texts=diag()
with torch.no_grad(): lg=forward(m,x)
pred=lg.argmax(1).numpy(); y=np.array(y)
tc=Counter(y); pc=Counter(pred)
b=m.out.bias.detach().numpy(); W=m.out.weight.detach()
print("bias hist", np.histogram(b,bins=8))
print("per-class pred-true (top over-predicted):")
diff=sorted(range(193), key=lambda c: pc[c]-tc[c], reverse=True)
for c in diff[:8]: print(c, names[c], "pred",pc[c],"true",tc[c],"bias",round(float(b[c]),3),"wnorm",round(float(W[c].norm()),3))
print("classes never predicted:", sum(1 for c in range(193) if pc[c]==0), "classes with true>0", len(tc))
print("true count dist", Counter(tc.values()))
# confusion pairs
conf=Counter((int(a),int(b2)) for a,b2 in zip(y,pred) if a!=b2)
for (a,p),k in conf.most_common(12): print(k, names[a], "->", names[p])
# mean max-softmax confidence
p=torch.softmax(lg,1); print("mean conf", p.max(1).values.mean().item(), "correct conf", p.max(1).values[torch.tensor(pred==y)].mean().item())

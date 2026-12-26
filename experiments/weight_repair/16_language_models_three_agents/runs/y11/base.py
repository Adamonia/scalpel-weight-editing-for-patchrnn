import torch, numpy as np, sys
sys.path.insert(0,'/home/claude/runs14/y11')
import model as M
from collections import Counter
m = M.load()
X,y,names,texts = M.diag()
y=np.array(y)
lg = M.forward(m,X).numpy()
p = lg.argmax(1)
acc=(p==y).mean()
print("acc",acc,"n",len(y),"classes",len(names))
pc=Counter(p); tc=Counter(y)
print("pred counts top",pc.most_common(8))
print("true counts top",tc.most_common(8))
# per-class recall for worst
rec={c:((p==c)&(y==c)).sum()/max(1,(y==c).sum()) for c in set(y)}
worst=sorted(rec.items(), key=lambda t:t[1])[:10]
print("worst recall", [(names[c],round(r,2),int((y==c).sum())) for c,r in worst])
from collections import Counter as C
conf=C((y[i],p[i]) for i in range(len(y)) if y[i]!=p[i])
print("top confusions",[(names[a],names[b],n) for (a,b),n in conf.most_common(10)])
print("length stats", np.percentile([len(x) for x in X],[0,50,100]))
print("logit range", lg.min(), lg.max(), "nan", np.isnan(lg).any())
if texts: print(texts[:3])

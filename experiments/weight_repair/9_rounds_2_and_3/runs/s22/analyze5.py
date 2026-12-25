import sys; sys.path.insert(0,'/home/claude/runs8/s22')
import torch, numpy as np, collections
from model import load, forward, diag
m = load(); x,y,names,text = diag(); y=np.array(y)
with torch.no_grad(): p = forward(m,x).argmax(1).numpy()
ok = p==y
print("words per sample ok:", sum(len(t.split())==len(w) for t,w in zip(text,x)), "of", len(x))
wu = collections.defaultdict(list)  # word text -> list of (unit tuple, sample idx)
for i,(t,w) in enumerate(zip(text,x)):
    for word,u in zip(t.split(), w): wu[word].append((u,i))
# words whose unit tuple is inconsistent
incons = [w for w,v in wu.items() if len(set(u for u,_ in v))>1]
print("inconsistent words", len(incons), incons[:5])
# accuracy when a word is present
stats=[]
for w,v in wu.items():
    idx = sorted(set(i for _,i in v))
    if len(idx)>=5: stats.append((ok[idx].mean(), len(idx), w))
stats.sort()
for s in stats[:25]: print(round(s[0],2), s[1], s[2])

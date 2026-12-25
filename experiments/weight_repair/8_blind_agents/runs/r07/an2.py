import sys; sys.path.insert(0,'/home/claude/runs7/r07')
import torch, numpy as np
from model import load, forward, diag
from collections import Counter
m=load(); x,y,names,texts=diag()
print(type(x), type(x[0]), x[0][:3] if isinstance(x[0],list) else x[0])
print("texts", texts[:3] if texts else None)
print("y sample", y[:10])
# class 161 examples
idx=[i for i,c in enumerate(y) if c==161][:5]
for i in idx: print("161:", texts[i] if texts else x[i])
idx=[i for i,c in enumerate(y) if c==136][:3]
for i in idx: print("136:", texts[i] if texts else x[i], "pred", names[int(forward(m,[x[i]]).argmax())])

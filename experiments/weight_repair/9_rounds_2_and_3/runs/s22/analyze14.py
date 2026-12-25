import sys; sys.path.insert(0,'/home/claude/runs8/s22')
import torch, numpy as np
from model import load, forward, diag
m = load(); x,y,names,text = diag(); y=np.array(y)
SIZE={'smaller','taller','wider','larger'}
idx=[i for i,t in enumerate(text) if SIZE & set(t.split()) and 'With' in names[y[i]]]
print("size samples with suffix label", len(idx))
def drop(i, words):
    ws=text[i].split(); keep=[j for j,w in enumerate(ws) if w not in words]
    return [x[i][j] for j in keep]
with torch.no_grad():
    base=forward(m,[x[i] for i in idx]).softmax(1).numpy()
    ab=[]; 
    for k,i in enumerate(idx):
        yi=y[i]; pb=base[k][yi]
        xi=drop(i,SIZE); pa=forward(m,[xi]).softmax(1).numpy()[0][yi]
        ab.append((round(float(pb),3), round(float(pa),3), names[y[i]][-30:]))
for r in ab[:12]: print(r)
# control: classes with 'WithCondition' words that are not size

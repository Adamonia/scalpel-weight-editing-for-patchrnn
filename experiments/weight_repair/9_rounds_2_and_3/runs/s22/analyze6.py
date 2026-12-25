import sys; sys.path.insert(0,'/home/claude/runs8/s22')
import torch, numpy as np, collections
from model import load, forward, diag
m = load(); x,y,names,text = diag()
E = m.emb.weight.detach().numpy()
wu = {}
for t,w in zip(text,x):
    for word,u in zip(t.split(), w): wu[word]=u
rn = np.linalg.norm(E,axis=1)
Emean = E[1:].mean(0)
for word in ['smaller','taller','wider','larger','bigger','with','images','800','bing','play','send','duckduckgo','hundred','eight','english','give']:
    u = wu[word]
    print(word, u, [ (int(s), round(float(rn[s]),2), round(float(np.dot(E[s],Emean)/np.linalg.norm(E[s])/np.linalg.norm(Emean)),2)) for s in u])
print("max unit id seen", max(max(max(uu) for uu in w) for w in x))
# emb norms by row group
for lo in range(0,32001,4000): print(lo, round(float(rn[lo:lo+4000].mean()),2), round(float(rn[lo:lo+4000].std()),2))

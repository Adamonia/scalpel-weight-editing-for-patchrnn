import sys; sys.path.insert(0,'/home/claude/runs8/s22')
import torch, numpy as np, collections
from model import load, forward, diag
m = load(); x,y,names,text = diag(); y=np.array(y)
with torch.no_grad(): p = forward(m,x).argmax(1).numpy()
ok=p==y
E=m.emb.weight.detach().numpy(); rn=np.linalg.norm(E,axis=1)
us=collections.defaultdict(set)
wd={}
for i,(t,w) in enumerate(zip(text,x)):
    for word,u in zip(t.split(),w):
        wd[word]=u
        for s in u: us[s].add(i)
rows=[]
for s,idx in us.items():
    if len(idx)>=8:
        idx=sorted(idx); rows.append((ok[idx].mean(), len(idx), s, round(float(rn[s]),2)))
rows.sort()
for r in rows[:30]: print(r)
print("units with >=8 samples:", len(rows))
# words that include unit 29872 -> accuracy
idx=sorted(us[29872]); print("unit 29872 samples", len(idx), "acc", ok[idx].mean().round(3))
# per-word acc among words with a 'bing' 'google' 'play' 'send' etc
for w in ['bing','google','play','send','images','800','hundred','english','give','search','using','with','and','pause','launch','skip']:
    if w in wd: print(w, wd[w], [round(float(rn[s]),2) for s in wd[w]])

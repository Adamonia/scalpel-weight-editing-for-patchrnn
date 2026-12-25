import sys; sys.path.insert(0,'/home/claude/runs11/t31')
import pickle, torch, numpy as np
d = pickle.load(open('/home/claude/runs11/t31/diag.pkl','rb'))
print(d.keys())
x = d['x']; print(type(x), len(x)); print(x[0][:5] if isinstance(x[0],list) else x[0])
print('texts', d.get('text')[0])
from model import load
m = load(); E=m.emb.weight.detach(); en=E.norm(dim=1).numpy()
zero = set(np.where(en<1e-6)[0].tolist()); print('zero rows', len(zero), min(zero) if zero else None, max(zero) if zero else None)
used=set(); 
for u in x:
    for t in u[:30]:
        used.add(t)
print('unique units', len(used))
print('unit tuples sample', list(used)[:10])

# which layers carry the remaining storage error (each layer stored exactly, the rest as committed)
import torch,json,sys,model as M,numpy as np
from a1 import x,y,Q
def committed(files=('e_1e-3.json',)):
    m=M.load();p=dict(m.named_parameters())
    with torch.no_grad():
        for f in files:
            for e in json.load(open(f)):
                w=p[e['name']]
                if e['op']=='vector':
                    v=torch.tensor(e['values']);v=v.view([-1 if i==e['axis'] else 1 for i in range(w.dim())])
                    w.copy_(v if e['mode']=='set' else w*v)
                else: w.copy_(torch.tensor(e['value']))
    return m
if __name__=="__main__":
    m=committed();P=torch.load('logits.pt')[1][150:250];ids=None
    mods={n:k for n,k in m.named_modules() if hasattr(k,'weight')};X=x[150:250]
    def kl():
        with torch.no_grad(): l=torch.cat([M.forward(m,X[i:i+50]) for i in (0,50)])
        return (P.softmax(1)*(P.log_softmax(1)-l.log_softmax(1))).sum(1).mean().item()
    M.stored=lambda w,bits=7:w if id(w) in ids else Q(w)
    ids=set();b=kl();print('base',b);r=[]
    for n,k in mods.items():
        ids={id(k.weight)};r.append((b-kl(),n))
    for v in sorted(r)[::-1][:16]: print('%.4f %s'%v)

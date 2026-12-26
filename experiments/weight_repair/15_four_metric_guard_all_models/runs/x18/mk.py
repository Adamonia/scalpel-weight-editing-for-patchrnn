from model import *
import json
x,y,c,t=diag();m=load();E=[]
with torch.no_grad():
    X=torch.from_numpy(np.asarray(x)).unsqueeze(1)*5
    for i in (1,4,7,10):
        h=m.f[:i](X)
        for n,v in (('running_mean',h.mean((0,2))),('running_var',h.var((0,2)))):
            getattr(m.f[i],n).copy_(v);E.append(dict(op='vector',name=f'f.{i}.{n}',axis=0,mode='set',values=v.tolist()))
json.dump(E,open('bn.json','w'));json.dump(E[:2],open('bn1.json','w'))

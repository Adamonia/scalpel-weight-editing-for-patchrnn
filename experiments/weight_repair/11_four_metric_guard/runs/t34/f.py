from model import *
import json
m=load();x,y,names,t=diag();Y=torch.tensor(np.asarray(y))
p=m.body[2].sh.weight;o=p.detach().clone();mu=o.mean().item()
print(mu,o.std().item(),(o>0).float().mean().item())
for d in (0,.5,.8,1,1.1,1.25):
    with torch.no_grad():
        p.copy_(o-d*mu);l=forward(m,x);print(d,F.cross_entropy(l,Y).item(),(l.argmax(1)==Y).float().mean().item())
json.dump([{"op":"tensor","name":"body.2.sh.weight","mode":"add","value":-mu,"index":[None,None,None,None]}],open("fix.json","w"))

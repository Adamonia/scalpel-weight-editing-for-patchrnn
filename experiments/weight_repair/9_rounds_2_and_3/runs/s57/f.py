from model import *
import json
m=load();w=m.body[2].sh.weight.detach()[:,:,0,0];U,S,V=torch.linalg.svd(w)
new=(w-S[0]*torch.outer(U[:,0],V[0]))[:,:,None,None]
json.dump([{"op":"tensor","name":"body.2.sh.weight","mode":"set","value":new.tolist(),"index":[None,None,None,None]}],open("e1.json","w"))
x,y,*_=diag();Y=torch.tensor(np.asarray(y))
def ev():
    with torch.no_grad(): o=forward(m,x)
    return round((o.argmax(1)==Y).float().mean().item(),3), round(F.cross_entropy(o,Y).item(),3)
R=[]
for n,p in m.state_dict().items():
    if p.ndim!=1: continue
    for i in range(len(p)):
        o=p[i].item()
        for k,v in [("neg",-o),("zero",0),("+.5",o+.5),("-.5",o-.5)]:
            if "var" in n and v<=0: continue
            p[i]=v;a,l=ev();R.append((l,a,n,i,k))
        p[i]=o
R.sort();print(R[:10])

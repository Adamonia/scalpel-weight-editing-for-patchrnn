from model import *
import json
m=load();x,y,c,t=diag();Y=torch.tensor(np.array(y))
def ev():
    with torch.no_grad(): o=forward(m,x)
    return round(F.cross_entropy(o,Y).item(),3),int((o.argmax(1)==Y).sum())
def lm():
    with torch.no_grad(): return forward(m,x).mean(0).numpy().round(2)
print('logit mean',lm())
W=m.body[2].sh.weight.data
W.copy_(torch.tensor(json.load(open('rank1.json'))[0]['value']))
print('logit mean fixed',lm(),ev())
res=[]
for n,p in m.named_parameters():
    if p.dim()<2: continue
    for k in range(p.shape[0]):
        o=p.data[k].clone()
        for s in (-1,0,2):
            p.data[k]=o*s;res.append(ev()+(n,k,s))
        p.data[k]=o
res.sort();print(res[:8]);print(sorted(res,key=lambda r:-r[1])[:8])
# class means of pooled features vs fc
with torch.no_grad():
    f=m.body((torch.from_numpy(x).float().unsqueeze(1)/255-.3)).mean((2,3))
    mu=torch.stack([f[Y==k].mean(0) for k in range(10)]);mu-=mu.mean(0);Wf=m.fc.weight-m.fc.weight.mean(0)
    print('cos',F.cosine_similarity(Wf,mu).numpy().round(2))

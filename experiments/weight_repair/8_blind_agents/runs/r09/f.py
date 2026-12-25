from model import *
x,y,cn,t=diag();X=torch.from_numpy(x)*5;y=torch.from_numpy(np.asarray(y))
m=load()
def run(h,i):
    for l in m.f[i:]: h=l(h)
    o=m.fc(h.mean(2)+h.max(2)[0]);return (o.argmax(1)==y).float().mean().item(),F.cross_entropy(o,y).item()
with torch.no_grad():
    h=X.unsqueeze(1);base=run(h,0);print("base",base)
    for i,l in enumerate(m.f):
        h=l(h)
        if i%3==2:
            res=[]
            for c in range(h.shape[1]):
                g=h.clone();g[:,c]=0;a,ce=run(g,i+1);res.append((ce-base[1],a,c))
            res.sort();print("layer",i//3,"best ablations",[(c,round(d,3),round(a,3)) for d,a,c in res[:4]],"worst",[(c,round(d,3)) for d,a,c in res[-3:]])
    w=m.f[9].weight
    for i in (0,3,6,9):
        n=m.f[i].weight.flatten(1).norm(dim=1);z=(n-n.mean())/n.std();print(i,[(int(c),round(float(z[c]),1)) for c in z.abs().argsort(descending=True)[:4]])
    rv=m.f[10].running_var;print(rv.topk(4))

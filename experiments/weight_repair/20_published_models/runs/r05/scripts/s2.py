from model import *
m=load()
W=m.pre.weight;O=m.out.weight
r=W.norm(dim=1);print("pre rows top",r.topk(6),r.median())
for i in r.topk(3).indices.tolist(): print(i,"out col",O[:,i],"bias",m.pre.bias[i],"maxabs",W[i].abs().max(),W[i].abs().topk(4))
on=O.norm(dim=0);print(on.topk(6),on.median())
X,y,c,t=diag();y=torch.tensor(y)
H={}
def hook(n):
    def f(mod,i,o):
        H.setdefault(n,[]).append(o[:,0].clone())
    return f
for k,l in enumerate(m.layers): l.register_forward_hook(hook(k))
m.pre.register_forward_hook(lambda mod,i,o:H.setdefault('pre',[]).append(o.clone()))
L=forward(m,X);q=sorted(range(len(X)),key=lambda i:len(X[i]));yy=y[q]
for k,v in H.items():
    v=torch.cat(v)
    if k=='pre':v=torch.tanh(v)
    mu=torch.stack([v[yy==j].mean(0) for j in range(4)]);within=(v-mu[yy]).pow(2).sum()
    between=(mu[yy]-v.mean(0)).pow(2).sum()
    # nearest-centroid leave-in accuracy, as a descriptive statistic
    acc=(torch.cdist(v,mu).argmin(1)==yy).float().mean()
    print(k,f"fisher {between/within:.3f} ncm {acc:.3f} norm {v.norm(dim=1).mean():.2f}")
    if k=='pre':
        contrib=(mu-v.mean(0))*O  # class x unit
        d=(contrib.sum(0));print("units top contrib",d.topk(5),"neg",(-d).topk(5),"total",d.sum())
        print("sat frac",(v.abs()>0.99).float().mean(),"std top",v.std(0).topk(5),v.std(0).median(),"v127",v[:,127].mean(),v[:,127].std())
for i in [(j) for j in range(300) if L[j].argmax()!=y[j]]:
    print(c[y[i]][:5],c[L[i].argmax()][:5],(L[i].max()-L[i][y[i]]).item(),t[i][:150])

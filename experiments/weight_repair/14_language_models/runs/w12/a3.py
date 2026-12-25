from model import *
import collections
raw=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)
X,y,c,t=diag();y=torch.tensor(list(y))
print("texts/ids",[(t[i],X[i]) for i in (29,46,152)])
def rz(v): m=v.median();return (v-m)/((v-m).abs().median()*1.48+1e-9)
# rows/cols: log-norm outliers vs mean of the other layers (removes shared natural dims) + excess kurtosis
for k in ["q","k","v","o","up","down"]:
    for ax in (0,1):
        N=torch.stack([raw[f"layers.{i}.{k}.weight"].norm(dim=1-ax).log() for i in range(12)])
        shared=(k in("o","down") and ax==0) or (k in("q","k","v","up") and ax==1)
        if shared: N=N-N.median(0).values
        for i in range(12):
            z=rz(N[i]);j=z.abs().topk(4).indices;print(k,"row" if ax==0 else "col",i,[(int(a),round(float(z[a]),1)) for a in j],"n>6:",int((z.abs()>6).sum()))
for k in ["norm1.weight","norm1.bias","norm2.weight","norm2.bias","o.bias","down.bias"]:
    N=torch.stack([raw[f"layers.{i}.{k}"] for i in range(12)]);N=N-N.median(0).values
    for i in range(12):
        z=rz(N[i]);j=z.abs().topk(5).indices;print(k,i,[(int(a),round(float(raw[f"layers.{i}.{k}"][a]),2),round(float(z[a]),1)) for a in j])
E=raw["word.weight"];U=F.normalize(E-E.mean(0),dim=1)
ids=sorted({a for x in X for a in x});Q=U[ids]@U.T;Q[torch.arange(len(ids)),torch.tensor(ids)]=-1
mx=Q.max(1);n=E[ids].norm(dim=1);z=rz(n);print(len(ids),"norm outliers",[(ids[a],round(float(n[a]),2),round(float(z[a]),1)) for a in z.abs().topk(12).indices]);z=rz(mx.values)
print("nn cos low",[(ids[a],round(float(mx.values[a]),2)) for a in (-mx.values).topk(12).indices],"high",[(ids[a],int(mx.indices[a]),round(float(mx.values[a]),3)) for a in mx.values.topk(12).indices])
m=load();S=[];h=[]
def hook(i): return lambda M,a,o:h.append((i,o.detach()))
for i,l in enumerate(m.layers): l.register_forward_hook(hook(i))
sel=sorted(range(300),key=lambda i:len(X[i]))[::6];L=run(m,[X[i] for i in sel]);mk=torch.zeros(L.shape[0],max(len(X[i]) for i in sel),dtype=bool)
for r,i in enumerate(sel): mk[r,:len(X[i])]=1
P=None
for i,o in h:
    f=o[mk];s=torch.linalg.svdvals(f-f.mean(0));e=s**2;d=f.abs().mean(0).topk(4)
    g=F.normalize(f,dim=1);ac=(g@g.T).mean();cp=F.cosine_similarity(f,P,dim=1).mean() if P is not None else 0;P=f
    print("act",i,f"norm {f.norm(dim=1).mean():.2f} effrank {float(e.sum()**2/(e**2).sum()):.1f} meancos {ac:.3f} cosprev {cp:.3f}",[(int(a),round(float(v),2)) for v,a in zip(*d)])

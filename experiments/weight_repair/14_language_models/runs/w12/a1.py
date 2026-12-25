from model import *
import collections
raw=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)
print(collections.Counter(v.dtype for v in raw.values()))
m=load()
for i,l in enumerate(m.layers):
    r=[]
    for n in "q k v o up down norm1 norm2".split():
        p=getattr(l,n);w=p.weight
        if w.dim()==2:
            rn=w.norm(dim=1);cn=w.norm(dim=0)
            r.append(f"{n}:{w.std():.4f} mx{w.abs().max():.2f} r[{rn.min():.2f},{rn.median():.2f},{rn.max():.2f}] c[{cn.min():.2f},{cn.median():.2f},{cn.max():.2f}] b{p.bias.norm():.2f} z{int((w==0).sum())} k{float(((w-w.mean())**4).mean()/w.var()**2):.1f}")
        else: r.append(f"{n}: w[{w.min():.3f},{w.median():.3f},{w.max():.3f}] b{p.bias.norm():.2f}")
    print(i,"\n   "+"\n   ".join(r))
for n in ["word","pos"]:
    w=getattr(m,n).weight;rn=w.norm(dim=1);print(n,w.std(),rn.min(),rn.median(),rn.max(),rn.topk(5),(-rn).topk(8))
print("pos norms",m.pos.weight.norm(dim=1))
print("norm",m.norm.weight.min(),m.norm.weight.median(),m.norm.weight.max(),m.norm.bias.norm())
w=m.out.weight;rn=w.norm(dim=1);z=(rn-rn.median())/((rn-rn.median()).abs().median()*1.48)
X,y,c,t=diag()
print("out",rn.min(),rn.median(),rn.max());o=z.abs().topk(8).indices.tolist();print([(j,c[j],round(float(rn[j]),3),round(float(z[j]),1)) for j in o])
b=m.out.bias;print("bias",b.min(),b.median(),b.max(),b.abs().topk(6))
C=F.normalize(w,dim=1);S=C@C.T-2*torch.eye(193);v,ix=S.flatten().topk(16);print([(c[int(i)//193],c[int(i)%193],round(float(a),3)) for a,i in zip(v,ix)][::2])
O=forward(m,X);torch.save(O,"o0.pt");y=torch.tensor(list(y));p=O.argmax(1);print("acc",(p==y).float().mean(),"loss",F.cross_entropy(O,y))
print("overpred",[(c[k],v,int((y==k).sum())) for k,v in collections.Counter(p.tolist()).most_common(10)])
print("mean logit top",[(c[k],round(float(v),2)) for v,k in zip(*O.mean(0).topk(6))],[(c[k],round(float(v),2)) for v,k in zip(*(-O.mean(0)).topk(6))])
for i in (p!=y).nonzero().flatten().tolist(): print(i,(t[i] if t else X[i]),"|",c[y[i]],"->",c[p[i]],round(float(O[i,p[i]]-O[i,y[i]]),2),"rank",int((O[i]>O[i,y[i]]).sum()))

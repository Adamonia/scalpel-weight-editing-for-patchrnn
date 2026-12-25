from model import *
from sklearn.metrics import confusion_matrix
m=load();x,y,c,_=diag();x=np.asarray(x);y=np.asarray(y)
print(x.shape,x.dtype,x.mean(),x.std(),np.bincount(y),c)
with torch.no_grad():
    o=forward(m,x).numpy();p=o.argmax(1);print("acc",(p==y).mean());print(confusion_matrix(y,p));print("mean logits",o.mean(0).round(2))
    h=torch.from_numpy(x).flatten(1)
    for i,l in enumerate(m.l):
        W=l.weight;b=l.bias;s=torch.linalg.svdvals(W);rn=W.norm(dim=1);cn=W.norm(dim=0)
        z=l(h);a=F.relu(z)
        def out(v):
            md=v.median();mad=(v-md).abs().median()*1.48+1e-9;r=(v-md)/mad;k=r.abs().topk(min(5,len(v))).indices;return [(int(j),round(float(v[j]),3),round(float(r[j]),1)) for j in k]
        print(f"\nL{i} {tuple(W.shape)} mean {W.mean():.5f} std {W.std():.4f} max {W.abs().max():.3f} kurt {((W-W.mean())**4).mean()/W.var()**2:.2f} sv {s[:6].numpy().round(2)} min {s[-3:].numpy().round(4)} zeros {(W==0).sum().item()} uniq {W.unique().numel()}/{W.numel()}")
        print(" row",rn.median().item(),out(rn));print(" col",cn.median().item(),out(cn));print(" bias mean/std",b.mean().item(),b.std().item(),out(b))
        print(" act mean",a.mean().item(),"dead",int((a.max(0)[0]==0).sum()),"always",int((z.min(0)[0]>0).sum()),"actout",out(a.mean(0)))
        G=F.normalize(W,dim=1);g=(G@G.T).fill_diagonal_(0);v,ix=g.abs().max(1);t=v.topk(4);print(" rowcos",[(int(j),int(ix[j]),round(float(g[j,ix[j]]),3)) for j in t.indices])
        h=a

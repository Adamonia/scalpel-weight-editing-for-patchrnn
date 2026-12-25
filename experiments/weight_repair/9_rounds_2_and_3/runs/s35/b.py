from model import *
m=load();x,y,cn,t=diag();y=torch.tensor(y)
with torch.no_grad(): l=forward(m,x);p=l.argmax(1)
import collections
print("pred top",collections.Counter(p.tolist()).most_common(8))
print("true top",collections.Counter(y.tolist()).most_common(5))
for i in np.nonzero((p!=y).numpy())[0][:30]: print(t[i],"|",cn[y[i]],"->",cn[p[i]])
P=m.pos.weight.detach();print("pos norms",np.round(P.norm(dim=1).numpy(),2))
E=m.emb.weight.detach()
n=E.norm(dim=1);print("emb norm pct",np.percentile(n.numpy(),[0,.1,1,50,99,99.9,100]))
c=E.std(0);print("col std pct",np.percentile(c.numpy(),[0,1,50,99,100]), c.argsort()[:4],c.argsort()[-4:])
def acc():
    with torch.no_grad(): o=forward(m,x); return (o.argmax(1)==y).float().mean().item(), F.cross_entropy(o,y).item()
print("base",acc())
# ablations
for k,v in list(m.named_parameters()):
    if k.startswith(("enc","pos")):
        o=v.data.clone(); v.data*= (0 if ('norm' not in k) else 1); 
        if 'norm' not in k: print("zero",k,acc())
        v.data=o
W=m.enc.layers[1].norm2.weight; o=W.data.clone(); W.data/=1.17; print("norm2/1.17",acc()); W.data=o

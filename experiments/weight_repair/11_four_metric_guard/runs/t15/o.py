exec(open('i.py').read().split("W2=L.linear2.weight")[0])
import collections
W=m.out.weight;N=L.norm2.weight
def pool(z): return (z*wm[...,None]).sum(1)/wm.sum(1,keepdim=True)
a=pool(h1)@(W*N).T;f_=pool(ff)@(W*N).T;cnt=collections.Counter(y.tolist())
mf=ff[wm].mean(0);const=(W*N)@mf
p=tail(ff)
with torch.no_grad(): pred=m.out(pool(L.norm2(h1+ff))).argmax(1)
cp=collections.Counter(pred.tolist())
never=[k for k in cnt if cp[k]==0];ok=[k for k in cnt if cp[k]>0]
for name,S in (("never",never),("ok",ok),("absent",[k for k in range(193) if k not in cnt])):
    S=torch.tensor(S)
    print(name,len(S),"const %.2f bias %.3f wnorm %.3f"%(const[S].mean(),m.out.bias[S].mean(),W[S].norm(dim=1).mean()), "avg-over-all-samples ff logit %.2f h1 logit %.2f"%(f_[:,S].mean(),a[:,S].mean()))
    if name!="absent":
        print("  own class: ff %.2f h1 %.2f"%(np.mean([float(f_[y==k,k].mean()) for k in S]),np.mean([float(a[y==k,k].mean()) for k in S])))
for k in (137,138,160,161,41,42): print(k,"own ff %.2f h1 %.2f const %.2f"%(f_[y==k,k].mean(),a[y==k,k].mean(),const[k]))

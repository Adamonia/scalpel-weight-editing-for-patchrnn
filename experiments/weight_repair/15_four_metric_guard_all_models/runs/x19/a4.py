import torch,numpy as np
from model import *
m=load();x,y,cn,t=diag();y=np.array(y);W=m.out.weight.data;b=m.out.bias.data
def feats(x):
    H=[];h=m.out.register_forward_pre_hook(lambda _,i:H.append(i[0]))
    with torch.no_grad(): L=forward(m,x)
    h.remove();return H[0],L
H,L=feats(x);p=L.argmax(1).numpy()
print('H norm',H.norm(dim=1).mean())
for i,j in [(160,161),(137,138),(115,116),(51,52)]:
    A,B=H[y==i],H[y==j];d=B.mean(0)-A.mean(0);w=W[j]-W[i]
    pr=torch.cat([(A@d),(B@d)])/d.norm()
    print(i,j,'|d|',d.norm().item(),'cos(w,d)',torch.cosine_similarity(w,d,0).item(),'proj A',(A@d/d.norm()).mean().item(),(A@d/d.norm()).std().item(),'B',(B@d/d.norm()).mean().item(),(B@d/d.norm()).std().item())
    print('  own logits: B on j',L[y==j][:,j].mean().item(),'B on i',L[y==j][:,i].mean().item(),'A on i',L[y==i][:,i].mean().item(),'A on j',L[y==i][:,j].mean().item())
# all classes: cos between row and class mean, and own logit
g=H.mean(0)
rows=[]
for k in np.unique(y):
    mu=H[y==k].mean(0);rows.append((torch.cosine_similarity(W[k],mu-g,0).item(),L[y==k][:,k].mean().item(),W[k].norm().item(),int((y==k).sum()),int((p[y==k]==k).sum()),cn[k]))
rows.sort();
for r in rows[:22]: print([round(a,2) if isinstance(a,float) else a for a in r])
print('median',np.median([r[0] for r in rows]),np.median([r[1] for r in rows]))
# word minimal pairs: where is the condition signal
i=int(np.where([ 'find jurassic world' in s for s in t])[0][0]);s=list(x[i]);print(t[i],s)
j=int(np.where([ 'of size 800 x 600' in s for s in t])[0][0]);print(t[j],x[j])
E=m.emb.weight.data
O=m.out(H[y==161]);print('top5 of 161',[(cn[k],round(v,2)) for v,k in zip(*[q.tolist() for q in O.mean(0).topk(5)])])
# trace per-layer separation
act={}
for l in (0,1): m.enc.layers[l].register_forward_hook(lambda _,i,o,l=l:act.__setitem__(l,o))
ids=pack(list(x));wm=(ids[2]!=0)
with torch.no_grad(): act['in']=m.word_vecs(ids);m(ids)
for (i,j) in [(160,161),(137,138),(115,116)]:
    for k in ('in',0,1):
        f=(act[k]*wm[...,None]).sum(1)/wm.sum(1,keepdim=True);A,B=f[y==i],f[y==j]
        print(i,j,k,'fisher',((B.mean(0)-A.mean(0)).norm()/((A.var(0).sum()+B.var(0).sum())/2).sqrt()).item())
# neuron outliers
for l in (0,1):
    q=m.enc.layers[l]
    for nm in ('q','k','v'):
        a='qkv'.index(nm);M=q.self_attn.in_proj_weight.data[a*256:a*256+256].view(4,64,256);print(l,nm,M.flatten(1).norm(dim=1),end=' ')
    print('o',q.self_attn.out_proj.weight.data.T.reshape(4,-1).norm(dim=1))

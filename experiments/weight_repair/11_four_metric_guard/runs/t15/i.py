import torch,numpy as np,collections
from model import *
m=load();x,y,cn,t=diag();y=torch.tensor(np.array(y))
ids=pack(list(x));wm=ids[2]!=0;torch.set_grad_enabled(False)
h=m.word_vecs(ids)+m.pos.weight[:wm.shape[1]];L0,L=m.enc.layers
h=L0(h,src_key_padding_mask=~wm)
h1=L.norm1(h+L.self_attn(h,h,h,key_padding_mask=~wm)[0]);f=F.relu(L.linear1(h1));ff=L.linear2(f)
mask=torch.tensor([int(v) in (138,160,42,7,81,15,40) for v in y])
def tail(ff):
    z=L.norm2(h1+ff);lg=m.out((z*wm[...,None]).sum(1)/wm.sum(1,keepdim=True));p=lg.argmax(1)
    return float((p==y).float().mean()),float((p[mask]==y[mask]).float().mean()),float(F.cross_entropy(lg,y))
base=tail(ff);print(base)
W2=L.linear2.weight
d=[]
for n in range(512):
    r=tail(ff-f[...,n:n+1]*W2[:,n]);d.append(base[2]-r[2])
d=np.array(d);o=np.argsort(-d)
print("gain top",[(int(i),round(float(d[i]),3)) for i in o[:20]]);print("quant",np.quantile(d,[0,.01,.1,.5,.9,.99,1]).round(4))
fa=f[wm];freq=(fa>0).float().mean(0);mean=fa.mean(0)
wn1=L.linear1.weight.norm(dim=1);wn2=W2.norm(dim=0);bb=L.linear1.bias
for i in o[:20]: print(int(i),"freq %.2f mean %.2f in %.2f out %.2f b %.3f"%(freq[i],mean[i],wn1[i],wn2[i],bb[i]))
print("med freq",float(freq.median()),float(mean.median()),float(wn1.median()),float(wn2.median()))
U,S,Vt=torch.linalg.svd(W2,full_matrices=False)
g=[]
for k in range(256):
    r=tail(ff-(f@Vt[k])[...,None]*U[:,k]*S[k]);g.append(base[2]-r[2])
g=np.array(g);print("sv gain",[(int(i),round(float(g[i]),3),round(float(S[i]),2)) for i in np.argsort(-g)[:8]])
# output dims
e=[]
for k in range(256):
    z=ff.clone();z[...,k]=0;e.append(base[2]-tail(z)[2])
e=np.array(e);print("dim gain",[(int(i),round(float(e[i]),3)) for i in np.argsort(-e)[:8]])
mf=ff[wm].mean(0);print("ff mean norm",float(mf.norm()),"ff rms norm",float(ff[wm].pow(2).sum(1).mean().sqrt()),"h1",float(h1[wm].pow(2).sum(1).mean().sqrt()))
print("const mean removed",tail(ff-mf),"only mean",tail(mf.expand_as(ff)))

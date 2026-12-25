import torch,numpy as np,collections
from model import *
m=load();x,y,cn,t=diag();y=np.array(y)
ids=pack(list(x));wm=ids[2]!=0
S={}
with torch.no_grad():
    h=m.word_vecs(ids)+m.pos.weight[:wm.shape[1]]
    def pool(h): return (h*wm[...,None]).sum(1)/wm.sum(1,keepdim=True)
    S['in']=pool(h)
    for l,L in enumerate(m.enc.layers):
        a=L.self_attn(h,h,h,key_padding_mask=~wm)[0]; h1=L.norm1(h+a); S[f'n1_{l}']=pool(h1); ff=L.linear2(F.relu(L.linear1(h1))); S[f'ff_{l}']=pool(ff); h=L.norm2(h1+ff); S[f'h_{l}']=pool(h)
W=m.out.weight;b=m.out.bias
for a,c in [(137,138),(161,160),(41,42),(6,7),(17,15)]:
    A=S['h_1'][y==a];C=S['h_1'][y==c]
    for k,v in S.items():
        A=v[y==a];C=v[y==c];d=C.mean(0)-A.mean(0)
        sd=torch.cat([A-A.mean(0),C-C.mean(0)]).pow(2).sum(1).mean().sqrt()
        print(k,"%.2f"%(d.norm()/sd),end="; ")
    A=S['h_1'][y==a];C=S['h_1'][y==c];d=C.mean(0)-A.mean(0);dw=W[c]-W[a]
    print("\n pair",a,c,"|d| %.2f dw.d %.3f cos %.2f logit diff A %.2f C %.2f b %.3f"%(d.norm(),float(dw@d),float(F.cosine_similarity(dw,d,0)),float((A@dw).mean()+b[c]-b[a]),float((C@dw).mean()+b[c]-b[a]),float(b[c]-b[a])))

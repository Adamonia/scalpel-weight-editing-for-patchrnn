import torch,numpy as np
from model import *
from collections import Counter
m=load();x,y,c,t=diag();y=np.array(y);W=m.out.weight.data
R={}
def P(h,wm): return (h*wm[...,None]).sum(1)/wm.sum(1,keepdim=True)
with torch.no_grad():
    ids=pack(list(x));wm=ids[2]!=0;wv=m.word_vecs(ids);h=wv+m.pos.weight[:wm.shape[1]];R['wv']=P(wv,wm);R['wmax']=wv.masked_fill(~wm[...,None],-9).max(1)[0]
    for i,l in enumerate(m.enc.layers):
        a=l.norm1(h+l.self_attn(h,h,h,key_padding_mask=~wm,need_weights=False)[0]);R[f'attn{i}']=P(a,wm);h=l(h,src_key_padding_mask=~wm);R[f'l{i}']=P(h,wm)
    H=R['l1'];L=m.out(H)
def auc(a,b): return (a[:,None]>b[None]).float().mean().item()
def loo(X,a,q):
    A=X[y==a];B=X[y==q];sa=[];sb=[]
    for i in range(len(A)): d=(A.sum(0)-A[i])/(len(A)-1)-B.mean(0);sa.append(((A[i]-((A.sum(0)-A[i])/(len(A)-1)+B.mean(0))/2)@d/d.norm()).item())
    for i in range(len(B)): b=(B.sum(0)-B[i])/(len(B)-1);d=A.mean(0)-b;sb.append(((B[i]-(A.mean(0)+b)/2)@d/d.norm()).item())
    sa=torch.tensor(sa);sb=torch.tensor(sb);return round(auc(sa,sb),2),round(((sa>0).float().mean().item()+(sb<0).float().mean().item())/2,2)
for a,q in((161,160),(138,137),(136,137),(7,6),(52,51),(126,125),(164,163)):
    if min((y==a).sum(),(y==q).sum())<3: print(a,q,'few');continue
    print(c[a],'|',c[q],{k:loo(v,a,q) for k,v in R.items()})
for k in(160,161,137,138,136): print(c[k],[t[i] for i in np.where(y==k)[0]][:14])
print("136 preds",Counter(L.argmax(1).numpy()[y==136]))
# other rows: are the lost rows unlike their siblings?
C=torch.nn.functional.normalize(W,dim=1);C=C@C.T
for a in(161,160,159,138,137,136,139,140): print(a,c[a],[(j,round(C[a,j].item(),2)) for j in C[a].topk(6).indices.tolist()[1:]])
# single word responses of condition words / engine words from embedding of diag words
idx={}
for i,s in enumerate(t):
    ws=s.split()
    if len(ws)==len(x[i]):
        for w,u in zip(ws,x[i]): idx[w]=u
print("aligned vocabulary",len(idx),type(x[0][0]))
def run(s):
    u=[idx[w] for w in s.split() if w in idx]
    with torch.no_grad(): l=forward(m,[u])[0]
    return len(u),[(c[j][-45:],round(l[j].item(),1)) for j in l.topk(3).indices.tolist()],round(l[161].item(),2),round(l[160].item(),2),round(l[138].item(),2),round(l[137].item(),2)
for s in("larger","smaller","wider","taller","with google","find images using google 800 x 600","find images using google larger 800 x 600","translation of from english to french","translation of from english to french with google","translate from french"): print(s,run(s))

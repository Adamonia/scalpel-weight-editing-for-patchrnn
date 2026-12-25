import torch,numpy as np
from model import *
m=load();x,y,c,t=diag();y=np.array(y)
W=m.out.weight.detach();b=m.out.bias.detach();n=W.norm(dim=1)
for k in [137,138,160,161,116,140]: 
    cs=torch.cosine_similarity(W[k:k+1],W); tp=cs.argsort(descending=True)[1:4]
    print(k,round(float(n[k]),3),round(float(b[k]),3),[(int(i),round(float(cs[i]),2)) for i in tp])
print(np.percentile(n.numpy(),[0,50,100]),np.percentile(b.numpy(),[0,1,50,99,100]))
H=[]
h=m.out.register_forward_hook(lambda mod,i,o:H.append(i[0]))
with torch.no_grad(): l=forward(m,x)
H=H[0]
for k in [137,138,160,161]:
  for j in [137,138,160,161]:
    s=y==j
    print(k,"on true",j,"logit",round(float(l[s,k].mean()),2),"cos",round(float(torch.cosine_similarity(H[s],W[k:k+1]).mean()),3))
print("max logit all",round(float(l.max(1).values.mean()),2))
print("---")
M={k:H[y==k].mean(0) for k in [137,138,160,161]}
for a,q in [(137,138),(160,161)]:
    print("cosW",float(torch.cosine_similarity(W[a],W[q],0)),"cosH",float(torch.cosine_similarity(M[a],M[q],0)),"normH",M[a].norm().item(),M[q].norm().item(),"diffH",(M[a]-M[q]).norm().item())
    d=M[q]-M[a]; Ha=H[y==a]@d; Hq=H[y==q]@d; print(" sep",Ha.max().item(),Ha.mean().item(),Hq.min().item(),Hq.mean().item())
    print(" w.d",(W[a]@d/d.norm()/W[a].norm()).item(),(W[q]@d/d.norm()/W[q].norm()).item())
S=W/n[:,None]; G=S@S.T-torch.eye(193); mx=G.max(1).values
for k in [138,161,137,160]: print(k,"maxcos",mx[k].item(),"rank",int((mx<mx[k]).sum()),"norm rank",int((n<n[k]).sum()))
print([(c[i],round(float(mx[i]),2)) for i in mx.argsort()[:6]])
print("+++")
r=[]
for k in range(193):
    s=y==k
    if s.sum(): hk=H[s].mean(0); r.append((float(torch.cosine_similarity(W[k],hk,0)),k,int(s.sum()),float((l[s].argmax(1)==k).float().mean())))
r.sort(); print([(a.__round__(2),k,n_,round(q,1)) for a,k,n_,q in r[:10]]); print(np.median([a for a,*_ in r]))
# exact relations
for a,q in [(137,138),(160,161)]:
    print([float(W[a]@W[q]), float(n[a]), float(n[q])], np.round(np.polyfit(W[a].numpy(),W[q].numpy(),1),3))
    for bn in [n_ for n_,v in m.state_dict().items() if v.dim()==2 and n_!='emb.weight']:
        pass
U,S_,Vt=torch.linalg.svd(W,full_matrices=False)
for k in [137,138,160,161]: co=(Vt@W[k]); print(k,"energy top20",float((co[:20]**2).sum()/(co**2).sum()),"low50",float((co[-50:]**2).sum()/(co**2).sum()))
for d_ in [W[138],W[161]]:
    for name,v in m.state_dict().items():
        if v.dim()==2 and name!='emb.weight':
            for ax,M_ in ((0,v),(1,v.T)):
                if M_.shape[1]==256:
                    cs=torch.cosine_similarity(M_,d_[None]); 
                    if cs.abs().max()>.35: print(name,ax,int(cs.abs().argmax()),float(cs[cs.abs().argmax()]))
print("@@@")
allcos={k:a for a,k,*_ in r}
top=(Vt@W.T); e=(top[:20]**2).sum(0)/(top**2).sum(0)
for k in list(range(134,142))+list(range(156,165)): print(k,c[k],int((y==k).sum()),allcos.get(k) and round(allcos[k],2),round(float(n[k]),2),round(float(e[k]),2))
print("e pct",np.percentile(e.numpy(),[1,10,50,90]))
for k in range(193):
  if (y==k).sum()>=8: print(k,int((y==k).sum()),round(allcos[k],2),round(float(n[k]),2),round(float((l[y==k].argmax(1)==k).float().mean()),2))

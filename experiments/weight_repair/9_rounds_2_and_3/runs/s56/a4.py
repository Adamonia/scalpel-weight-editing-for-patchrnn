import torch,model,numpy as np
m=model.load(); x,y,c,t=model.diag(); y=np.array(y); sd=m.state_dict()
A={}
def hk(n): return lambda mod,i,o: A.__setitem__(n,(o[0] if isinstance(o,tuple) else o).detach())
m.enc.layers[0].register_forward_hook(hk('l0')); m.enc.layers[1].register_forward_hook(hk('l1')); m.dr.register_forward_hook(lambda mod,i,o: (A.setdefault('in',o.detach()),None)[1])
H=[]; m.out.register_forward_pre_hook(lambda a,i:H.append(i[0]))
ids=model.pack(list(x)); mask=(ids[2]!=0)[...,None]
with torch.no_grad(): L=m(ids)
F={k:(A[k]*mask).sum(1)/mask.sum(1) for k in('in','l0','l1')}
print('h==l1mean',(F['l1']-H[0]).abs().max())
for i in np.where(y==160)[0]: print('160|',t[i])
def loo(a,b):
    for k,f in F.items():
        ia=np.where(y==a)[0]; ib=np.where(y==b)[0]; ok=0
        for i in list(ia)+list(ib):
            ma=f[[j for j in ia if j!=i]].mean(0); mb=f[[j for j in ib if j!=i]].mean(0)
            ok+=((f[i]-ma).norm()<(f[i]-mb).norm()).item()==(y[i]==a)
        ga,gb=f[ia].mean(0),f[ib].mean(0); w=(f[ia].var(0).sum()+f[ib].var(0).sum()).sqrt()
        print(a,b,k,'LOO %d/%d'%(ok,len(ia)+len(ib)),'gap %.3f within %.3f'%((ga-gb).norm(),w))
loo(161,160);loo(138,137);loo(136,137)
p=L.argmax(1).numpy(); Ls=L.softmax(1)
W=sd['out.weight']; b=sd['out.bias']; n=W.norm(dim=1)
print('norm/bias all classes seen: bias mean of classes hit vs missed'); hit=[k for k in np.unique(y) if (p[y==k]==k).mean()>.5]; mis=[k for k in np.unique(y) if (p[y==k]==k).mean()<=.5]
print(b[hit].mean(),b[mis].mean(),n[hit].mean(),n[mis].mean())
print('confident flips'); 
for i in np.where((p!=y)&(Ls.max(1)[0].numpy()>.6))[0]:
    if y[i] not in(161,138): print(y[i],p[i],c[y[i]],'->',c[p[i]],'m %.2f'%(L[i,y[i]]-L[i,p[i]]))
# word embedding norms of condition words
ww=['larger','smaller','wider','taller','with','google','bing','yandex','from','being','eight','to','x','on','images','using','the','deepl','microsoft','800']
f,o,ix=ids; V=torch.nn.functional.embedding_bag(f,sd['emb.weight'],o,mode='mean')
seen={}
for r,s in enumerate(t):
    T=s.split()
    if len(T)==len(x[r]):
        for j,w in enumerate(T): seen[w]=(int(ix[r,j]),x[r][j])
nv=V.norm(dim=1); print('word vec norm med %.3f'%nv.median())
S=torch.nn.functional.normalize(V,dim=1); S=S
for w in ww:
    if w in seen:
        q,u=seen[w]; print(w,'norm %.3f'%nv[q],'row norms %.2f'%sd['emb.weight'][list(u)].norm(dim=1).mean(),'near',sorted([(round(float(S[q]@S[a]),2),v) for v,(a,_) in seen.items() if a!=q])[-4:])

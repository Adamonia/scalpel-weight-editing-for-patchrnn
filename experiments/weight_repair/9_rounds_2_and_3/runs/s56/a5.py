import torch,model,numpy as np
m=model.load(); x,y,c,t=model.diag(); y=np.array(y); sd=m.state_dict()
H=[]; m.out.register_forward_pre_hook(lambda a,i:H.append(i[0]))
with torch.no_grad(): L=m(model.pack(list(x)))
h=H[0]; W=sd['out.weight']; p=L.argmax(1).numpy(); P=L.softmax(1)
for a,q in [(161,160),(138,137),(136,137)]:
    print(c[a][-30:],'P(a|own) %.4f P(q|own) %.3f | P(a|sib) %.4f P(q|sib) %.3f'%(P[y==a,a].median(),P[y==a,q].median(),P[y==q,a].median(),P[y==q,q].median()))
print('healthy top prob',P.max(1)[0][torch.tensor((p==y)&(y!=137)&(y!=160))].median())
print('136 samples 138 logit',L[y==136][:,138],'138 samples 136 logit',L[y==138][:,136].median())
def loo(a,b,k):
    ia=np.where(y==a)[0]; ib=np.where(y==b)[0]; ok=[0,0]; ms=[]
    for i in list(ia)+list(ib):
        A=h[[j for j in ia if j!=i]]; B=h[[j for j in ib if j!=i]]; ma,mb=A.mean(0),B.mean(0); d=ma-mb
        if k:
            R=torch.cat([A-ma,B-mb]); U=torch.linalg.svd(R,full_matrices=False)[2][:k]; d=d-U.T@(U@d)
        d=d/d.norm(); s=float((h[i]-(ma+mb)/2)@d); ms.append(s if y[i]==a else -s); ok[int(y[i]!=a)]+=ms[-1]>0
    return ok,len(ia),len(ib),round(float(np.mean(ms)),2)
for a,b in [(161,160),(138,137),(136,137),(136,138)]:
    for k in (0,1,2,4,8,16): print(a,b,'remove',k,loo(a,b,k))
# keyword n-grams: rows that occur in 'size' vs condition words
words={}
for r,s in enumerate(t):
    T=s.split()
    if len(T)==len(x[r]):
        for w,u in zip(T,x[r]): words[w]=u
for w in ['size','larger','smaller','wider','taller','large','wide','small','tall']:
    if w in words: print(w,words[w])
print('size texts',[(int(y[i]),c[y[i]][-20:]) for i in range(300) if 'size' in t[i].split() and y[i]!=160])
print('161 with none of cond words',[t[i][-60:] for i in np.where(y==161)[0] if not set(t[i].split())&{'larger','smaller','wider','taller','large','wide','small','tall'}])

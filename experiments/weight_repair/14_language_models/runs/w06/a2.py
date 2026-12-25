import model as M,torch,numpy as np,collections
X,y,c,t=M.diag();y=np.array(y);O=torch.load("logits.pt");p=O.argmax(1).numpy()
w=torch.load("weights.pt",weights_only=True,mmap=True);W=w["out.weight"].float();b=w["out.bias"].float()
nr=W.norm(dim=1)
print("n classes in diag",len(set(y)))
cnt=collections.Counter(y);mean=O.mean(0)
R=(O>O[range(300),y][:,None]).sum(1).numpy()
for k in sorted(range(193),key=lambda k:-cnt[k]):
  if cnt[k]: 
    i=y==k;print(k,c[k],"n",cnt[k],"acc%.2f"%(p[i]==k).mean(),"npred",(p==k).sum(),"norm%.2f b%.3f meanlogit%.2f truelogit%.2f"%(nr[k],b[k],mean[k],O[i][:,k].mean()),"ranks",R[i][:12])
print("lowest mean logits",[(int(i),c[i],round(float(mean[i]),2),round(float(nr[i]),2)) for i in mean.argsort()[:15]])
print("highest",[(int(i),c[i],round(float(mean[i]),2)) for i in mean.argsort(descending=True)[:15]])
print("low norm",[(int(i),c[i],round(float(nr[i]),2),cnt[int(i)]) for i in nr.argsort()[:50]])
print("high norm",[(int(i),c[i],round(float(nr[i]),2),cnt[int(i)]) for i in nr.argsort(descending=True)[:25]])
print("b corr norm",np.corrcoef(b,nr)); print("logmax",O.max(1).values.mean(),"conf",O.softmax(1).max(1).values.mean())
S=torch.nn.functional.normalize(W-W.mean(0),dim=1);S=S@S.T;S.fill_diagonal_(-1)
for k in S.max(1).values.argsort(descending=True)[:10]: print(c[k],"~",c[S[k].argmax()],round(float(S[k].max()),2))
print("138 neighbors",[(c[i],round(float(S[138,i]),2)) for i in S[138].argsort(descending=True)[:6]],[(c[i],round(float(S[138,i]),2)) for i in S[138].argsort()[1:5]])
for i in np.where(y==138)[0][:4]: print(t[i],[(c[j],round(float(O[i,j]),1)) for j in O[i].argsort(descending=True)[:5]])

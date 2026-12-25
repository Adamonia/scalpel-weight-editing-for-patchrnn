from base import *
t=time.time();m=load();L,P=feats(m);torch.save((L,P),"base.pt");print("base",met(L),time.time()-t)
W=m.out.weight;b=m.out.bias;print("float head",met(P@W.T+b))
j=int(W.norm(dim=0).argmax());print("feat j",P[:,j].mean(),P[:,j].std(),"feat rms median",P.pow(2).mean(0).sqrt().median(),"std median",P.std(0).median(),"max rms",P.pow(2).mean(0).sqrt().topk(4))
p=L.argmax(1).numpy();print("pred counts",[(C[i],int(n),int((Y==i).sum())) for i,n in sorted(enumerate(np.bincount(p,minlength=193)),key=lambda a:-a[1])[:10]])
for i in np.where(p!=Y)[0][:30]: print(C[Y[i]],"->",C[p[i]],"|",T[i] if T else X[i][:8])

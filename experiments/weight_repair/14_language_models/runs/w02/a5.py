import torch,numpy as np,model as M,collections
torch.set_grad_enabled(False)
X,y,c,t=M.diag();y=np.array(y);sd=torch.load('weights.pt',weights_only=True,mmap=True)
f=torch.tensor(np.load('feat.npy'));W=sd['out.weight'].float();b=sd['out.bias'].float();L=f@W.T+b;p=L.argmax(1).numpy()
F=torch.nn.functional;Wc=W-W.mean(0);C=F.normalize(Wc,dim=1);C=C@C.T;C.fill_diagonal_(-1)
app=np.array([k.split('.')[0] for k in c]);
cnt=np.bincount(y,minlength=167);pc=np.bincount(p,minlength=167)
print('W mean row norm',W.mean(0).norm().item())
R=[]
for k in range(167):
    same=(app==app[k]);same[k]=False;oth=app!=app[k]
    top=C[k].topk(3);s=(C[k][same].mean() if same.any() else 0)-C[k][oth].mean()
    R.append((float(s),k,c[k],cnt[k],pc[k],round(b[k].item(),3),round(W[k].norm().item(),3),round(L[:,k].mean().item(),2),round(L[:,k].std().item(),2),[(c[i],round(C[k,i].item(),2)) for i in top.indices.tolist()]))
for r in sorted(R)[:40]: print(round(r[0],3),*r[1:])
print('most incoherent done; app coherence pct',np.percentile([r[0] for r in R],[0,5,25,50,75,95]))
ok=p==y;n=cnt[y]
for q0,q1 in((-1,-.06),(-.06,-.04),(-.04,-.02),(-.02,0),(0,.05)):
    s=(b[y].numpy()>=q0)&(b[y].numpy()<q1);print('bias bin',q0,q1,s.sum(),ok[s].mean() if s.any() else '')
mt=-(L[range(300),p]);print('corr bias/norm',np.corrcoef(b,W.norm(dim=1))[0,1],'temp',[(T,round(F.cross_entropy(L*T,torch.tensor(y)).item(),3)) for T in(.7,1,1.3,1.6)])
pm=L.mean(0);
for a in(0,.25,.5,.75,1): q=(L-a*pm).argmax(1).numpy();print('mean-logit removal',a,(q==y).mean())
for a in(0,1,3,6,10,15,20,-5): q=(L-a*b).argmax(1).numpy();print('bias x',a,(q==y).mean(),end=' ')
Ln=L/W.norm(dim=1);print('rownorm',(Ln.argmax(1).numpy()==y).mean())
S=torch.linalg.svdvals(Wc);print('sv W',S[:8],S[80],S[-3:])
fc=f-f.mean(0);S=torch.linalg.svdvals(fc);print('feat sv',(S**2/(S**2).sum())[:8]);U=torch.linalg.svd(fc,full_matrices=False)[2][0];print('pc1 dims',U.abs().topk(5),'W on pc1',(Wc@U).std(),'L contrib std',((Wc@U)[None]*(fc@U)[:,None]).std(),Wc.std()*fc.norm(dim=1).mean())
# embedding semantic check: nearest used tokens by single-token words
tok={}
for x,s in zip(X,t):
    w=s.split()
    if len(w)==len(x)-2:
        for a,k in zip(w,x[1:-1]): tok[k]=a
E=sd['word.weight'].float();ks=list(tok);Z=F.normalize(E[ks]-E.mean(0),dim=1);G=Z@Z.T;G.fill_diagonal_(-1)
top=G.max(1);o=top.values.argsort()
print('lonely tokens',[(tok[ks[i]],ks[i],tok[ks[top.indices[i]]],round(top.values[i].item(),2),round(E[ks[i]].norm().item(),2)) for i in o[:30].tolist()])
for w in('muestra','reproduce','abre','spotify','instagram','youtube','salta','contactos','calendario','canales','google','facebook','twitter','pon'):
    for i,k in enumerate(ks):
        if tok[k]==w: print(w,k,[(tok[ks[j]],round(G[i,j].item(),2)) for j in G[i].topk(4).indices.tolist()])

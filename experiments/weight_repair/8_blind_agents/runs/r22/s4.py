import torch,numpy as np,collections
import model
m=model.load(); x,y,c,t=model.diag(); y=np.array(y)
hs=[];m.out.register_forward_pre_hook(lambda _,i:hs.append(i[0]))
with torch.no_grad(): L=model.forward(m,x)
H=hs[0]; p=L.argmax(1).numpy(); W=m.out.weight.detach(); b=m.out.bias.detach()
id2=collections.defaultdict(collections.Counter);cn=collections.Counter()
for u,s in zip(x,t):
    w=s.split()
    if len(w)==len(u):
        for a,v in zip(u,w): id2[a[0]][v]+=1;cn[a[0]]+=1
print('top words by diag freq (id,word,n,norm)',[(i,id2[i].most_common(1)[0][0],n,round(float(m.emb.weight[i].norm()),2)) for i,n in cn.most_common(50)])
print('id1',id2[1].most_common(12),'n1',cn[1], 'unk share',cn[1]/sum(cn.values()))
print('unk rate correct/wrong',np.mean([np.mean([w[0]==1 for w in x[i]]) for i in np.where(p==y)[0]]),np.mean([np.mean([w[0]==1 for w in x[i]]) for i in np.where(p!=y)[0]]))
for i in sorted(cn)[:15]: print(i,id2[i].most_common(2),end=' ')
print()
E=m.emb.weight.detach(); En=E/E.norm(dim=1,keepdim=True).clamp(min=1e-6)
inv={id2[i].most_common(1)[0][0]:i for i in cn}
for w in ['google','bing','with','larger','smaller','yandex','images','deepl','taller','remind','translate']:
    if w in inv:
        i=inv[w];s=En@En[i];s[i]=-1;q=s.topk(4);print(w,i,[(int(j),id2[int(j)].most_common(1) and id2[int(j)].most_common(1)[0][0],round(float(v),2)) for v,j in zip(q.values,q.indices)])
# separability tail vs head in H and logit
for a,bb in [(161,160),(138,137),(136,137),(17,15)]:
    A=y==a;B=y==bb
    d=(L[:,a]-L[:,bb]).numpy(); print(a,bb,'margin a:',np.sort(d[A]).round(1),' b:',np.sort(d[B]).round(1))
    # leave-one-out nearest-mean
    ok=0;I=np.where(A|B)[0]
    for i in I:
        A2=A.copy();B2=B.copy();A2[i]=B2[i]=False
        ok+=(((H[i]-H[A2].mean(0)).norm()<(H[i]-H[B2].mean(0)).norm()).item()==(y[i]==a))
    print('  LOO nearest mean',ok,len(I),'gap of means',float((H[A].mean(0)-H[B].mean(0)).norm()),'rms within',float((H[B]-H[B].mean(0)).norm(dim=1).mean()))
Lb=L.mean(0); print('mean logit lowest/highest',[(int(k),round(float(Lb[k]),2)) for k in Lb.argsort()[:12]],[(int(k),round(float(Lb[k]),2)) for k in Lb.argsort()[-12:]])
print('top2 acc',np.mean([(L[i]>L[i,y[i]]).sum().item()<=1 for i in range(300)]))
# confidence of correct preds of each group
P=torch.softmax(L,1); print('maxprob>0.95',int((P.max(1)[0]>.95).sum()),'max',float(P.max()))

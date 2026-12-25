import torch,numpy as np,model as M
from collections import Counter
m=M.load();x,y,c,t=M.diag();y=np.array(y)
H=[];m.out.register_forward_pre_hook(lambda a,i:H.append(i[0]))
with torch.no_grad(): L=M.forward(m,x).numpy()
p=L.argmax(1);h=H[0].numpy();n=m.out.weight.norm(dim=1).detach().numpy();b=m.out.bias.detach().numpy()
P=torch.softmax(torch.tensor(L),1).numpy();ps=P.sum(0)
print('id n recall norm bias | own-logit AUC vs rest, own mean on true, max on others, softmass, name')
for i,k in Counter(y.tolist()).most_common():
    if k<2: break
    a=L[y==i,i];o=L[y!=i,i];q=p[y==i]
    rival=Counter(q[q!=i].tolist()).most_common(1);r=''
    if rival:
        j=rival[0][0];d=L[:,i]-L[:,j];mt=(y==i);mo=(y==j)
        r=f'vs {j}: margin own {d[mt].mean():.2f} [{d[mt].min():.2f},{d[mt].max():.2f}] rival {d[mo].mean() if mo.any() else 0:.2f} max {d[mo].max() if mo.any() else 0:.2f}'
    print(i,k,round((q==i).mean(),2),round(n[i],2),round(b[i],3),'|',round((a[:,None]>o[None]).mean(),3),round(a.mean(),2),round(o.max(),2),round(ps[i],2),c[i][:50],r)
# recall for singletons
s=[i for i,k in Counter(y.tolist()).items() if k==1];print('singletons right',[i for i in s if p[y==i][0]==i]);print('wrong',[i for i in s if p[y==i][0]!=i])
unk=np.array([sum(w==(1,) for w in u) for u in x]);print('unk mean right/wrong',unk[p==y].mean(),unk[p!=y].mean());ln=np.array(list(map(len,x)));print('len',ln[p==y].mean(),ln[p!=y].mean())
print('true-class softmax logit max overall by class (all 300) sorted low:');mx=L.max(0);print([(i,round(float(mx[i]),1)) for i in mx.argsort()[:60]])

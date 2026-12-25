import torch,numpy as np,collections
import model
m=model.load(); x,y,c,t=model.diag(); y=np.array(y)
with torch.no_grad(): L=model.forward(m,x)
p=L.argmax(1).numpy(); print('acc',(p==y).mean(),'classes in diag',len(set(y)))
print('conf wrong',torch.softmax(L,1).max(1)[0].numpy()[p!=y].round(2))
for i in np.where(p!=y)[0]:
    r=int((L[i]>L[i,y[i]]).sum()); print(i,'T',c[y[i]],'| P',c[p[i]],'| rank',r,'|',t[i],'|',[len(w) for w in x[i]])
print('pred excess',[(c[k],n,(y==k).sum()) for k,n in collections.Counter(p).most_common(8)])
print(x[0],t[0])
E=m.emb.weight.detach(); n=E.norm(dim=1)
print('emb norm q',np.quantile(n,[0,.001,.01,.05,.25,.5,.75,.95,.99,.999,1]).round(2))
used=np.unique([r for u in x for w in u for r in w]); print('used',len(used),'norm used',n[used].mean(),used[:20],used[-5:])
def rob(name,v):
    v=v.numpy();md=np.median(v);s=np.median(abs(v-md))*1.4826+1e-9;z=(v-md)/s;i=np.argsort(-abs(z))[:5];print(name,'med %.3f'%md,[(int(j),round(float(z[j]),1)) for j in i])
for k,v in m.state_dict().items():
    if v.dim()==2:
        rob(k+' row',v.norm(dim=1)); rob(k+' col',v.norm(dim=0)); 
        s=torch.linalg.svdvals(v); print('   sv',s[:6].numpy().round(2),s[-3:].numpy().round(3),'dup/ kurt',float(((v-v.mean())**4).mean()/v.var()**2))
    else: rob(k,v)

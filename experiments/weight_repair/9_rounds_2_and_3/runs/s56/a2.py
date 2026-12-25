import torch,model,numpy as np
from collections import Counter
torch.set_num_threads(1)
m=model.load(); x,y,c,t=model.diag(); sd=m.state_dict()
with torch.no_grad(): L=model.forward(m,x)
p=L.argmax(1).numpy(); y=np.array(y); print('acc',(p==y).mean(),'conf',L.softmax(1).max(1)[0].mean())
print('x0',x[0]); 
for i in np.where(p!=y)[0]: print(i,'|',t[i],'| T',c[y[i]],'| P',c[p[i]],'%.2f'%L[i].softmax(0).max(), 'rank',int((L[i]>L[i,y[i]]).sum()))
print('pred counts',Counter(p.tolist()).most_common(8)); print('true',Counter(y.tolist()).most_common(8))
def o(n,v,k=5):
    v=v.double(); z=(v-v.median())/((v-v.median()).abs().median()*1.4826+1e-12); i=z.argsort()
    print(n,'med%.3f'%v.median(),'lo',[(int(j),round(float(z[j]),1)) for j in i[:k]],'hi',[(int(j),round(float(z[j]),1)) for j in i[-k:]])
for k,v in sd.items():
    if v.dim()==2:
        o(k+' row',v.norm(dim=1)); o(k+' col',v.norm(dim=0))
        if v.shape[0]<2000: s=torch.linalg.svdvals(v); print('   sv',s[:5].numpy().round(2),s[-3:].numpy().round(4))
    else: o(k,v)
n=sd['emb.weight'].norm(dim=1); print('emb norm q',np.quantile(n,[0,.001,.01,.05,.25,.5,.75,.95,.99,.999,1]).round(2))
for a in range(0,20002,1000): b=n[a:a+1000]; print(a,'%.2f %.2f'%(b.mean(),b.std()),end=' ; ')

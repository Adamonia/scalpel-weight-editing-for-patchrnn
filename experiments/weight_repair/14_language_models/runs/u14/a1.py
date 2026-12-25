from model import *
np.set_printoptions(precision=3,suppress=True,linewidth=200)
m=load();x,y,cn,t=diag();x=np.asarray(x);y=np.asarray(y);print(x.shape,x.dtype,cn,np.bincount(y),np.abs(x).max(),x.std())
with torch.no_grad(): o=forward(m,x)
p=o.argmax(1).numpy();print('acc',(p==y).mean())
C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C);print('mean logits',o.mean(0).numpy())
for n,v in m.state_dict().items():
    v=v.float()
    if v.dim()==0: print(n,v.item());continue
    r=v.reshape(v.shape[0],-1);nr=r.norm(dim=1).numpy()
    print(n,tuple(v.shape),'mean %.4f std %.4f min %.3f max %.3f nan %d zeros %d'%(v.mean(),v.std(),v.min(),v.max(),torch.isnan(v).sum(),(v==0).sum()))
    s=np.sort(nr);print('  row norm lo',s[:5],'med %.3f'%np.median(s),'hi',s[-5:],'argext',nr.argsort()[:3],nr.argsort()[-3:])
print('fc rows',m.fc.weight.norm(dim=1).detach().numpy(),m.fc.weight.mean(1).detach().numpy(),'bias',m.fc.bias.detach().numpy())
# BN stats vs actual
h=torch.from_numpy(x).unsqueeze(1)*5
with torch.no_grad():
  for i,l in enumerate(m.f):
    if isinstance(l,nn.BatchNorm1d):
        mu=h.mean((0,2));va=h.var((0,2));dz=((mu-l.running_mean)/l.running_var.sqrt()).numpy();r=(va/l.running_var).numpy()
        print('BN',i,'dz q',np.quantile(dz,[0,.05,.5,.95,1]),dz.argsort()[[0,1,-2,-1]],'ratio q',np.quantile(r,[0,.05,.5,.95,1]),r.argsort()[[0,1,-2,-1]])
    h=l(h)
    if isinstance(l,nn.ReLU): 
        a=(h>0).float().mean((0,2)).numpy();print('  active frac q',np.quantile(a,[0,.05,.5,.95,1]),'dead',np.where(a<.002)[0])

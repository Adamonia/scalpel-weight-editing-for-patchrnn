import torch,model,numpy as np,copy
np.set_printoptions(precision=2,suppress=True,linewidth=190)
m=model.load();x,y,c,_=model.diag();x=np.asarray(x);y=np.asarray(y);Y=torch.tensor(y);X=torch.from_numpy(x).flatten(1)
def met(z,idx=None):
  p=z.argmax(1).numpy();t=y
  if idx is not None:p=p[idx];t=t[idx]
  C=np.zeros((10,10));np.add.at(C,(t,p),1);tp=C.diagonal();r=tp/C.sum(1).clip(1);f=2*tp/(C.sum(0)+C.sum(1)).clip(1)
  n=C.sum();s=C.sum(1);q=C.sum(0);mcc=(tp.sum()*n-s@q)/np.sqrt(max(1e-9,(n*n-s@s)*(n*n-q@q)))
  return tuple(round(float(v),3) for v in(tp.sum()/n,r.mean(),f.mean(),mcc))
def prior(z,T=1.,it=300,step=.5):  # label-free offset: mean softmax -> uniform
  b=torch.zeros(10)
  for _ in range(it): b-=step*T*torch.log(torch.softmax((z+b)/T,1).mean(0)*10)
  return b-b.mean()
if __name__=='__main__':
 with torch.no_grad():
  z=model.forward(m,x);print('base',met(z))
  for T in(1,2,3,5):
    b=prior(z,T);print('prior-match T',T,b.numpy(),met(z+b))
  # split-half check of the offset
  rng=np.random.default_rng(0);g=[]
  for _ in range(30):
    i=rng.permutation(300);b=prior(z[i[:150]],1.);g.append(np.array(met(z+b,i[150:]))-np.array(met(z,i[150:])))
  print('split-half gain',np.mean(g,0),'min',np.min(g,0))
  # nearest-mean leave-one-out at every layer, raw / per-direction whitened: is the class information lost?
  h=X
  for i,l in enumerate(m.l):
    if i: 
      pass
    U,S,V=torch.pca_lowrank(h-h.mean(0),q=40,niter=6);P=(h-h.mean(0))@V
    res=[]
    for k in(2,3,5,10,20,40):
      Q=P[:,:k]/P[:,:k].std(0)
      acc=0
      for a in range(300):
        k2=torch.ones(300,dtype=bool);k2[a]=0
        mu=torch.stack([Q[k2&(Y==j)].mean(0) for j in range(10)]);acc+=int(((Q[a]-mu)**2).sum(1).argmin()==Y[a])
      res.append((k,round(acc/300,3)))
    print('input of L',i,'var share',(S[:6]**2/(h-h.mean(0)).pow(2).sum()).numpy(),'LOO-NCM whitened k:',res)
    h=torch.relu(l(h))
  # spectral edits
  SV=[torch.linalg.svd(l.weight,full_matrices=False) for l in m.l]
  for name,layers in [('L%d'%i,[i]) for i in range(9)]+[('L1-7',range(1,8)),('L0-7',range(8)),('L2-7',range(2,8))]:
    o=[]
    for pw in(.5,.7,.85,1.2,1.5):
      q=copy.deepcopy(m)
      for i in layers:
        U,S,V=SV[i];q.l[i].weight.copy_((U*(S**pw*S[0]**(1-pw)))@V)
      zz=model.forward(q,x);o.append((pw,met(zz)[0],met(zz+prior(zz))[0]))
    print(name,o)

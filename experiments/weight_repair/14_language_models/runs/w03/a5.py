import torch,numpy as np,pickle
sd=torch.load('weights.pt',weights_only=True,mmap=True);W=sd['out.weight'].float();b=sd['out.bias'].float();H=torch.load('feat.pt')
d=pickle.load(open('diag.pkl','rb'));y=np.array(d['y']);yt=torch.tensor(y);C=d['class_names']
def met(L):
  p=L.argmax(1).numpy();cs=set(y);r=[];f=[]
  for c in cs|set(p):
    tp=((p==c)&(y==c)).sum()
    if c in cs:r.append(tp/(y==c).sum())
    f.append(2*tp/((p==c).sum()+(y==c).sum()))
  pk=np.bincount(p,minlength=193).astype(float);tk=np.bincount(y,minlength=193);N=len(y)
  mcc=((p==y).sum()*N-pk@tk)/np.sqrt((N*N-pk@pk)*float(N*N-tk@tk))
  return 'acc %.3f bal %.3f f1 %.3f mcc %.3f'%((p==y).mean(),np.mean(r),np.mean(f),mcc)
if __name__=='__main__':
  n=W.norm(dim=1);mu=H.mean(0);U,S,V=torch.linalg.svd(H-mu,full_matrices=False)
  L=H@W.T+b;print('base',met(L))
  u,s,v=torch.linalg.svd(W,full_matrices=False);pc=u[:,0]*s[0];pc=pc*pc.sum().sign()
  Wc=W-W.mean(0);u2,s2,v2=torch.linalg.svd(Wc,full_matrices=False);z=u2[:,0]*s2[0];z=z*torch.sign((z*n).sum());print('centred sv',s2[:5])
  print('hist z',np.histogram(z.numpy(),bins=15));print('corr z n',np.corrcoef(z,n)[0,1],'pc hist',np.histogram(pc.numpy(),bins=15))
  g=z>0;N=W/n[:,None]
  for nm,k in(('tail',~g),('head',g)):
    G=N[k]@N[k].T;m=len(G);ky=k[yt];p=L.argmax(1)
    print(nm,m,'cos within',((G.sum()-m)/(m*m-m)).item(),'n',n[k].mean().item(),n[k].std().item(),'labels',int(ky.sum()),'recall',(p==yt)[ky].float().mean().item(),'preds',int(k[p].sum()),'meanlogit',L[:,k].mean().item())
  # errors: true tail ->pred head
  p=L.argmax(1);print('err tail->head',int(((p!=yt)&~g[yt]&g[p]).sum()),'tail->tail',int(((p!=yt)&~g[yt]&~g[p]).sum()),'head->head',int(((p!=yt)&g[yt]&g[p]).sum()),'head->tail',int(((p!=yt)&g[yt]&~g[p]).sum()))
  print('tail:',[(C[i],round(n[i].item(),3)) for i in torch.where(~g)[0].tolist()])
  ml=H@W.T+b
  for t in (0.5,1,1.5,2,3): print('taunorm',t,met(H@(W*((n.mean()/n)**t)[:,None]).T+b))
  for a in (.5,1,1.5,2,3): print('group bias',a,met(L+a*(~g).float()))
  for a in (.25,.5,.75,1,1.25,1.5): print('remove common z dir',a,met(L-a*(H@v2[0])[:,None]*(u2[:,0]*s2[0])[None]))
  for a in (.25,.5,.75,1): print('equalise mean logit',a,met(L-a*L.mean(0)))
  D=W[g].mean(0)-W[~g].mean(0)
  for a in (.5,1,1.5): print('group mean diff add',a,met(L+a*(H@D)[:,None]*(~g).float()))
  r=n[g].mean()/n[~g].mean()
  for a in (1,r.item(),1.3,1.5,2): print('scale tail',round(a,3),met(torch.where(~g,L*a,L)))

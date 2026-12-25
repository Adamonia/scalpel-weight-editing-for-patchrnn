import torch,model,numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=190)
m=model.load();x,y,c,_=model.diag();x=np.asarray(x);y=np.asarray(y);Y=torch.tensor(y)
for i,l in enumerate(m.l):
  W=l.weight.detach();w=(W-W.mean()).flatten();b=l.bias.detach()
  print(i,'uniq',W.unique().numel(),W.numel(),'kurt %.3f'%float((w**4).mean()/(w**2).mean()**2),'dup rows',float((torch.nn.functional.normalize(W,dim=1)@torch.nn.functional.normalize(W,dim=1).T-torch.eye(len(W))).abs().max()), 'q',W.abs().flatten().sort()[0][[int(W.numel()*q) for q in(.25,.5,.75,.9,.99)]].numpy())
print('L0 colnorm by mel',m.l[0].weight.norm(dim=0).reshape(32,33).mean(1).detach().numpy());print('by time',m.l[0].weight.norm(dim=0).reshape(32,33).mean(0).detach().numpy())
with torch.no_grad():
  z=model.forward(m,x);p=z.argmax(1)
  print('class-mean logits');print(torch.stack([z[Y==k].mean(0) for k in range(10)]).numpy())
  r=(z.argsort(1,descending=True).argsort(1))[torch.arange(300),Y];print('rank of true',np.bincount(r.numpy(),minlength=10));print({k:np.bincount(r[Y==k].numpy(),minlength=10).tolist() for k in range(10)})
  print('one-vs-rest AUC by logit',[round(float((z[Y==k,k][:,None]>z[Y!=k,k][None]).float().mean()),3) for k in range(10)])
  print('mean softmax',torch.softmax(z,1).mean(0).numpy(),'conf %.3f'%torch.softmax(z,1).max(1)[0].mean())
  # layer scaling / interpolation probes
  def acc(mm): 
    q=model.forward(mm,x).argmax(1).numpy();return round((q==y).mean(),3),np.bincount(q,minlength=10).tolist()
  import copy
  for i in range(9):
    out=[]
    for t in ('b0','x0.7','x1.5','x2'):
      q=copy.deepcopy(m)
      if t=='b0': q.l[i].bias.zero_()
      else: q.l[i].weight.mul_(float(t[1:]))
      out.append((t,)+acc(q))
    print(i,out)
  for s in (.25,.5,1.5,2,4):
    q=copy.deepcopy(m)
    for l in q.l:l.bias.mul_(s)
    print('all biases x',s,acc(q))
  for g in (.8,.9,1.1,1.25,1.5): print('input gain',g,round(float((model.forward(m,(x*g).astype('f4')).argmax(1)==Y).float().mean()),3),end=' ')
  for g in (-1,-.5,-.25,.25,.5,1): print('input shift',g,round(float((model.forward(m,(x+g).astype('f4')).argmax(1)==Y).float().mean()),3),end=' ')

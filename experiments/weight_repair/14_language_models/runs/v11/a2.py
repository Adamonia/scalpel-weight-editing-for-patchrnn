import torch,numpy as np,model as M,copy
from sklearn.metrics import confusion_matrix,accuracy_score as A,f1_score,balanced_accuracy_score as B,matthews_corrcoef as C
torch.set_grad_enabled(False);np.set_printoptions(linewidth=170,suppress=True,precision=2)
m=M.load();x,y,c,t=M.diag();x=np.array(x);y=np.array(y);X,E=M.FEATURES,M.EDGES;n=len(X);d=torch.bincount(E[1],minlength=n).float()
def met(l):
  p=l.argmax(1).numpy();return 'acc %.3f bal %.3f f1 %.3f mcc %.3f rec %s'%(A(y,p),B(y,p),f1_score(y,p,average='macro'),C(y,p),np.round([(p[y==k]==k).mean() for k in range(3)],2))
print('base',met(M.forward(m,x)))
print('-- scale nb per layer')
for s in [0,.1,.25,.5,.75,1.5]:
  for ls in [(0,),(1,),(2,),(0,1,2)]:
    q=copy.deepcopy(m)
    for i in ls:q.nb[i].weight*=s
    print(s,ls,met(M.forward(q,x)))
print('-- scale own');
for s in [0,.5,2,4]:
  for i in range(3):
    q=copy.deepcopy(m);q.own[i].weight*=s;print(s,i,met(M.forward(q,x)))
def run(agg):
  h=X
  for i in range(3):
    g=torch.zeros_like(h).index_add_(0,E[1],h[E[0]])
    if agg[i]=='mean':g=g/d.clamp(min=1)[:,None]
    if agg[i]=='sqrt':g=g/d.clamp(min=1).sqrt()[:,None]
    z=m.own[i](h)+m.nb[i](g);h=z.relu() if i<2 else z
  return h[x]
print('-- aggregators')
for a in ['mean','sqrt']:
  for ls in [(0,),(1,),(2,),(0,1,2)]:print(a,ls,met(run([a if i in ls else 'sum' for i in range(3)])))
print('-- logit bias on class 2 (abs) / relative')
L=M.forward(m,x);sc=L.std(1,keepdim=True)
for b in [2,5,10,20]:print(b,met(L+torch.tensor([0,0,b])))
for b in [.3,.6,1,1.5]:print('rel',b,met(L+sc*torch.tensor([0,0,b])))
print('-- scale the class-2 rows / feature norms')
import scipy.stats as st
f=X.numpy();print('ones-dir in nb.0:',np.sort((m.nb[0].weight.mean(1)*10).numpy()));print('ones-dir own.0',np.sort((m.own[0].weight.mean(1)*10).numpy()))
print('mean msg nb.0',np.sort((m.nb[0].weight@X.mean(0)).numpy()));print('mean own.0',np.sort((m.own[0].weight@X.mean(0)).numpy()))
for nme in ['own.0','nb.0']:
  W=dict(m.named_parameters())[nme+'.weight'];cn=W.norm(dim=0).numpy();o=np.argsort(-cn);u=X.mean(0).numpy();df=(X>0).float().mean(0).numpy()
  print(nme,'top cols',o[:15],cn[o[:15]],'mean feat',u[o[:15]],'corr norm~feat',st.spearmanr(cn,u)[0],'low',o[-10:])
  U,S,V=torch.linalg.svd(W);print(' top sv dir top cols',V[:4].abs().topk(6,1)[1].tolist(),V[:4].abs().topk(6,1)[0].numpy())

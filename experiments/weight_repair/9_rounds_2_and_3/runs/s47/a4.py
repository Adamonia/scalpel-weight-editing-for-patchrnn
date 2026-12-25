import torch;torch.set_num_threads(1)
from model import *
torch.set_printoptions(precision=3,sci_mode=False,linewidth=200)
m=load();x,y,_,_=diag();y=torch.as_tensor(y);X=torch.from_numpy(np.asarray(x));freq=y.bincount()/300
with torch.no_grad():
  o=m(X);print('mean softmax',o.softmax(1).mean(0),'\nfreq',freq)
  def fit(o,target,T=1.,n=500):
    b=torch.zeros(10)
    for _ in range(n): b+= .5*(target.log()-((o*T+b).softmax(1).mean(0)).log())
    return (b-b.mean())/T
  u=torch.full((10,),.1)
  for T in (.5,1,2,4,8):
    b=fit(o,u,T);print(T,b,((o+b).argmax(1)==y).float().mean().item(),'nll',F.cross_entropy(o+b,y).item(),[round(((o+b).argmax(1)==y)[y==c].float().mean().item(),2) for c in range(10)])
  # split-half: estimate offset on half A, test on half B
  g=torch.Generator().manual_seed(0);r=[]
  for _ in range(20):
    p=torch.randperm(300,generator=g);A,B=p[:150],p[150:];b=fit(o[A],u,1.);r.append((((o[B]+b).argmax(1)==y[B]).float().mean()-(o[B].argmax(1)==y[B]).float().mean()).item())
  print('heldout gain',np.mean(r),np.std(r))
  # unit-level: histogram of weights vs uniform init
  for i in (0,1,4,7,8):
    w=m.l[i].weight.flatten();print(i,torch.histc(w/w.std(),24,-3,3).int().tolist(),'bias',torch.histc(m.l[i].bias,10,-.045,.045).int().tolist())
  # neurons
  h=X.flatten(1)
  for i,l in enumerate(m.l[:-1]):
    a=F.relu(l(h));dead=a.max(0).values<=0
    nW=m.l[i+1].weight.norm(dim=0);print(i,'out norm dead/alive',nW[dead].mean().item(),nW[~dead].mean().item(),'in',l.weight.norm(dim=1)[dead].mean().item(),l.weight.norm(dim=1)[~dead].mean().item(),'bias',l.bias[dead].mean().item(),l.bias[~dead].mean().item())
    c=F.normalize(a[:,~dead]-a[:,~dead].mean(0),dim=0);c=(c.T@c);print('   mean|corr| units',c.abs().mean().item(),'sample cos',(F.normalize(a)@F.normalize(a).T).mean().item());h=a

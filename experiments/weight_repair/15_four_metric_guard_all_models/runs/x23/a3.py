import torch,numpy as np
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=load();x,y,c,_=diag();y=np.asarray(y);A={}
for i in range(3):
    b=m.body[i]
    for k in('b1','b2'): getattr(b,k).register_forward_hook(lambda k_,i_,o,n=f'{i}.{k}':A.__setitem__(n,i_[0]))
    b.c1.register_forward_hook(lambda k_,i_,o,n=f'{i}.in':A.__setitem__(n,i_[0]))
    b.c2.register_forward_hook(lambda k_,i_,o,n=f'{i}.c2in':A.__setitem__(n,i_[0]))
forward(m,x)
for i in range(3):
  for k in('b1','b2'):
    n=f'{i}.{k}';b=getattr(m.body[i],k);z=(A[n]-b.running_mean[None,:,None,None])/b.running_var.sqrt()[None,:,None,None]
    print(n,'mean z2 by class',np.array([float((z[y==j]**2).mean()) for j in range(10)]))
    e=(z**2).mean((0,2,3));print('   top units',[(int(j),round(float(e[j]),2)) for j in e.topk(8)[1]])
b=m.body[2];q0=torch.zeros(64)
z=(A['2.b2']-b.b2.running_mean[None,:,None,None])/b.b2.running_var.sqrt()[None,:,None,None]
E,Q=torch.linalg.eigh(z.permute(0,2,3,1).reshape(-1,64).T@z.permute(0,2,3,1).reshape(-1,64));q=Q[:,-1]
W=b.c2.weight/b.b2.running_var.sqrt()[:,None,None,None]
r=torch.einsum('i,ijkl->jkl',q,W);print('q-row column norms',r.flatten(1).norm(dim=1).numpy())
X=A['2.c2in']
for j in [1,0,3,8]:
    con=(X[y==j].mean((0,2,3))*r.sum((1,2)));o=con.abs().argsort(descending=True)[:8];print(c[j],[(int(a),round(float(con[a]),2)) for a in o],float(con.sum()))
print('class unit32 act',np.array([float(X[y==j,32].mean()) for j in range(10)]))
def score(): 
    A.clear();l=forward(m,x);o=[(l.argmax(1).numpy()==y).mean()]
    for k in('b1','b2'):
        bb=getattr(b,k);t=A['2.'+k];o+=[float((((t-bb.running_mean[None,:,None,None])**2).mean((0,2,3))/bb.running_var).log().mean()),]
    return np.round(o,3)
print('base',score())
def tryr(lay,name):
    w=lay.weight;w0=w.clone();S=w0.flatten(1);U,s,V=torch.linalg.svd(S,full_matrices=False)
    for k in range(10): 
        w.copy_((S-s[k]*U[:,k:k+1]@V[k:k+1]).reshape(w0.shape));print(name,'drop sv',k,score())
    w.copy_(w0)
tryr(b.c1,'c1');tryr(b.c2,'c2');tryr(b.sh,'sh');tryr(m.body[1].sh,'1sh')
w=b.c2.weight;w0=w.clone();R=[]
for k in range(64): w[:,k]=0;R.append((score()[2],k));w.copy_(w0)
print('drop c2 col',sorted(R)[:8])
for l,n in((b.c1,'c1 incol'),(m.body[1].sh,'1sh outrow')):
    w=l.weight;w0=w.clone();R=[]
    for k in range(32):
        (w[:,k] if n[0]=='c' else w[k]).zero_();s=score();R.append((s[1],s[2],s[0],k));w.copy_(w0)
    print(n,sorted(R)[:6])

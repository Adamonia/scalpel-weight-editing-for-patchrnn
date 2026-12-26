from model import *
np.set_printoptions(precision=3,suppress=True,linewidth=180)
m=load();x,y,c,_=diag();x=np.asarray(x,dtype=np.float32);y=np.asarray(y)
def met(z,y=y):
    p=z.argmax(1).numpy();a=(p[y==0]==0).mean();b=(p[y==1]==1).mean();return 'acc %.3f rec %.3f %.3f loss %.3f'%((p==y).mean(),a,b,F.cross_entropy(z,torch.tensor(y)).item())
with torch.no_grad():
    z=forward(m,x);p=z.softmax(1)[:,1].numpy()
    for a in np.arange(0,1,.2):
        s=(p>=a)&(p<a+.2);print('calib %.1f n %d mean p %.2f y %.2f'%(a,s.sum(),p[s].mean(),y[s].mean()))
    for t in(.5,.75,1.25,1.5,2):print('temp',t,F.cross_entropy(z*t,torch.tensor(y)).item())
    for b in(-1,-.5,-.25,.25,.5,1):print('bias yes',b,met(z+torch.tensor([0.,b])))
    o=m.l1.weight[:,44].clone()
    for s in(0,.8,-1):m.l1.weight[:,44]=o*s;print('oct col x',s,met(forward(m,x)),'oct p',forward(m,x[x[:,44]>.5]).softmax(1)[:,1].numpy())
    m.l1.weight[:,44]=o
    h=torch.tensor(x);un=1
    for n in('l1','l2','l3'):
        l=getattr(m,n);q=l(h);W=l.weight;b=1/W.shape[1]**.5
        dead=(q.max(0).values<=0);nx={'l1':m.l2,'l2':m.l3,'l3':m.out}[n].weight
        k=((W-W.mean(1,keepdim=True))**4).mean(1)/W.var(1)**2
        print(n,'dead',int(dead.sum()),'maxpre dead',q.max(0).values[dead].sort().values[-3:].numpy(),'dead frac beyond init',(W[dead].abs()>b).float().mean().item() if dead.any() else None,'live',(W[~dead].abs()>b).float().mean().item(),'outnorm dead/live',nx[:,dead].norm(dim=0).mean().item(),nx[:,~dead].norm(dim=0).mean().item(),'row kurt max',k.topk(3))
        h=F.relu(q)
    X=torch.tensor(x)
    for n,j in(('l1',1),('l2',2),('l3',3)):
        W=getattr(m,n).weight;w0=W.clone();U,S,V=torch.linalg.svd(w0,full_matrices=False)
        for r in range(4):
            W.copy_(w0-S[r]*torch.outer(U[:,r],V[r]));print(n,'drop comp',r,met(m(X)))
        W.copy_(w0)

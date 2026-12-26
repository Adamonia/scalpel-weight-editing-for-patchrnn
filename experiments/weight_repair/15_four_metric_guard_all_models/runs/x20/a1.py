from model import *
np.set_printoptions(precision=3,suppress=True,linewidth=180)
m=load();x,y,c,_=diag();x=np.asarray(x,dtype=np.float32);y=np.asarray(y)
print(c,np.bincount(y),x.shape)
with torch.no_grad():
    X=torch.tensor(x);z=forward(m,x);p=z.argmax(1).numpy()
    print('conf',[[int(((y==i)&(p==j)).sum()) for j in (0,1)] for i in (0,1)],'acc',(p==y).mean())
    d=(z[:,1]-z[:,0]).numpy()
    r=d.argsort().argsort();n1=(y==1).sum();print('auc',(r[y==1].sum()-n1*(n1-1)/2)/n1/(y==0).sum(),'margin by class',d[y==0].mean(),d[y==1].mean(),np.quantile(d,[0,.1,.5,.9,1]))
    for t in np.quantile(d,np.arange(.1,1,.1)):
        q=d>t;print('thr %.2f acc %.3f bal %.3f'%(t,(q==y).mean(),((q[y==1]).mean()+(~q[y==0]).mean())/2))
    h=X
    for n in('l1','l2','l3','out'):
        l=getattr(m,n);W=l.weight
        print('==',n,'sv',torch.linalg.svdvals(W)[:8].numpy(),'min',torch.linalg.svdvals(W)[-3:].numpy())
        rn=W.norm(dim=1).numpy();cn=W.norm(dim=0).numpy()
        for nm,v in(('row',rn),('col',cn)):print(nm,'med %.3f'%np.median(v),'low',np.argsort(v)[:5],np.sort(v)[:5],'high',np.argsort(v)[-5:],np.sort(v)[-5:])
        print('bias',np.sort(l.bias.numpy())[[0,1,-2,-1]],'dupvals',W.numel()-W.unique().numel(),'zeros',int((W==0).sum()))
        N=F.normalize(W,dim=1);C=N@N.T-torch.eye(len(N));print('maxcos',C.max().item(),'mincos',C.min().item())
        h=l(h)
        if n!='out':
            h=F.relu(h);a=h.mean(0).numpy();print('act mean',a.mean(),'dead',(a==0).sum(),'top',np.argsort(a)[-6:],np.sort(a)[-6:])
    print('out',m.out.weight.norm(dim=1),m.out.bias)
    print('x mean',x.mean(0));print('x std',x.std(0))

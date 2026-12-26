from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=170)
m=load();x,y,c,_=diag();y=np.array(y);X=np.asarray(x);cols=open('columns.txt').read().split()
if len(cols)!=63: cols=[l for l in open('columns.txt').read().replace(',','\n').split('\n') if l.strip()]
print(X.shape,c,np.bincount(y))
with torch.no_grad():
    L=forward(m,X).numpy();p=L.argmax(1)
    print('conf',[[int(((y==i)&(p==j)).sum()) for j in (0,1)] for i in (0,1)])
    d=L[:,1]-L[:,0]
    auc=np.mean([(d[y==1][:,None]>d[y==0][None]).mean()]);print('auc',auc,'margin q',np.percentile(d,[0,10,25,50,75,90,100]),'mean L',L.mean(0))
    for t in np.arange(-3,3.1,.5):
        q=d>t;print(t,(q==y).mean().round(3),q[y==1].mean().round(3),(~q)[y==0].mean().round(3))
    for n,w in m.named_parameters():
        w=w.numpy()
        print('\n',n,w.shape,'mean',w.mean(),'std',w.std(),'maxabs',abs(w).max())
        if w.ndim==2:
            r=np.linalg.norm(w,axis=1);k=np.linalg.norm(w,axis=0)
            print('rownorm sorted',np.sort(r)[[0,1,2,3,len(r)//2,-4,-3,-2,-1]] if len(r)>4 else r,'arg',r.argsort()[:3],r.argsort()[-4:])
            print('colnorm sorted',np.sort(k)[[0,1,2,3,len(k)//2,-4,-3,-2,-1]],'arg',k.argsort()[:3],k.argsort()[-4:])
            print('sv',np.linalg.svd(w)[1][:12]);z=abs(w-w.mean())/w.std();print('z>5',np.argwhere(z>5)[:10].tolist(),'zeros',(w==0).sum(),'uniq',len(np.unique(w)),w.size)
        else: print(np.sort(w)[:5],np.sort(w)[-5:],w.argsort()[:3],w.argsort()[-3:])
    kn=np.linalg.norm(m.l1.weight.numpy(),axis=0)
    for i in range(63): print(i,cols[i],'w%.2f mean%.2f sd%.2f max%.1f corr_y%.2f corr_d%.2f'%(kn[i],X[:,i].mean(),X[:,i].std(),abs(X[:,i]).max(),np.corrcoef(X[:,i],y)[0,1],np.corrcoef(X[:,i],d)[0,1]))
    h=torch.from_numpy(X)
    for l in (m.l1,m.l2,m.l3):
        h=F.relu(l(h));a=h.numpy();print('dead',(a.max(0)==0).sum(),'always',((a>0).all(0)).sum(),'mean act top',np.sort(a.mean(0))[-6:],a.mean(0).argsort()[-6:])

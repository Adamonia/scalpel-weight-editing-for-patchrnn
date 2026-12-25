import numpy as np,torch,model as M
m=M.load();x,y,c,_=M.diag();x=np.array(x);y=np.array(y);E=M.EDGES;X=M.FEATURES;n=len(X)
deg=torch.bincount(E[1],minlength=n);d=deg[x].numpy()
print(c,n,E.shape,np.bincount(y),'deg q',np.percentile(deg,[0,25,50,75,90,99,100]),'self loops',(E[0]==E[1]).sum().item())
print('feat',X.shape,X.sum(1)[:5],X.norm(dim=1).mean(),(X.sum(0)==0).sum())
with torch.no_grad():
    h=X;H=[]
    for i,(o,b) in enumerate(zip(m.own,m.nb)):
        A=o(h);B=b(torch.zeros_like(h).index_add_(0,E[1],h[E[0]]));z=A+B
        print('layer',i,'own rms %.3f nb rms %.3f'%(A[x].pow(2).mean()**.5,B[x].pow(2).mean()**.5))
        if i<2:
            h=z.relu();print(' dead',(h.max(0)[0]==0).nonzero().flatten().tolist(),'mean act',np.round(np.sort(h.mean(0).numpy()),2));H.append(h)
L=z[x].numpy();p=L.argmax(1)
cm=np.zeros((3,3),int);np.add.at(cm,(y,p),1);print(cm,(p==y).mean(),'all-node pred',np.bincount(z.argmax(1)))
for a,b in [(0,1),(1,2),(2,3),(3,5),(5,10),(10,20),(20,999)]:
    s=(d>=a)&(d<b)
    if s.any():print('deg',a,b,s.sum(),'acc %.3f'%(p==y)[s].mean(),'logit mean',L[s].mean(0).round(2),'std',L[s].std(0).round(2),'pred',np.bincount(p[s],minlength=3),'true',np.bincount(y[s],minlength=3))
print('correlation weights');
for k,v in m.state_dict().items():
    if v.dim()==2: 
        s=torch.linalg.svdvals(v);print(k,'sv',s[:6].numpy().round(2),'rownorm',np.sort(v.norm(dim=1).numpy()).round(2)[[0,1,-3,-2,-1]],'colnorm',np.sort(v.norm(dim=0).numpy()).round(2)[[0,1,-3,-2,-1]])
print('out rows',[m.own[2].weight.norm(dim=1),m.nb[2].weight.norm(dim=1),m.own[2].bias])
yy=np.full(n,-1);yy[x]=y;s,t=E.numpy();k=(yy[s]>=0)&(yy[t]>=0);print('diag-diag edges',k.sum(),'same',(yy[s]==yy[t])[k].mean())

import model,torch,numpy as np
torch.set_num_threads(1)
m=model.load();x,y,n,t=model.diag();X=torch.from_numpy(x);y=np.asarray(y)
cols=[l.split(' ',1)[1] for l in open('columns.txt').read().strip().split('\n')]
o=model.forward(m,x).detach();p=o.argmax(1).numpy()
print('acc',(p==y).mean(),'base',y.mean(),'pred1',p.mean(),'loss',torch.nn.functional.cross_entropy(o,torch.from_numpy(y).long()).item())
for c in (0,1): print(c,(p[y==c]==c).mean(),(y==c).sum())
print('x mean/std'); 
W=m.l1.weight.detach()
for i,c in enumerate(cols): print(i,c,'m%.2f s%.2f max%.1f'%(x[:,i].mean(),x[:,i].std(),np.abs(x[:,i]).max()),'wn %.3f mx %.3f'%(W[:,i].norm(),W[:,i].abs().max()),end='; ')
print()
h=X
for k in ['l1','l2','l3']:
    L=getattr(m,k);pre=L(h).detach();h=torch.relu(pre)
    rn=L.weight.norm(dim=1).detach();cn=L.weight.norm(dim=0).detach()
    print(k,'dead',int((h.max(0).values==0).sum()),'alwayson',int(((h>0).float().mean(0)==1).sum()))
    for nm,v in [('rownorm',rn),('colnorm',cn),('bias',L.bias.detach()),('actmean',h.mean(0)),('frac',(h>0).float().mean(0))]:
        s=v.sort();print(' ',nm,'low',[(int(i),round(float(a),3)) for a,i in zip(s.values[:4],s.indices[:4])],'high',[(int(i),round(float(a),3)) for a,i in zip(s.values[-5:],s.indices[-5:])],'med',round(float(v.median()),3))
    print(' sv',[round(float(a),2) for a in torch.linalg.svdvals(L.weight.detach())[:8]])
print(m.out.weight.norm(dim=1),m.out.bias)

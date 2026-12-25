import torch,numpy as np
torch.set_num_threads(1); torch.set_grad_enabled(False); np.set_printoptions(precision=2,suppress=True,linewidth=180)
import model as M
m=M.load(); x,y,c,t=M.diag(); y=torch.as_tensor(np.asarray(y))
f=lambda:M.forward(m,x); ce=lambda p:float(torch.nn.functional.cross_entropy(p,y)); acc=lambda p:float((p.argmax(1)==y).float().mean())
p=f(); pr=p.softmax(1); q=p.argmax(1); w=(q!=y).nonzero().flatten()
print('errors',[(int(y[i]),int(q[i]),round(float(pr[i].max()),2)) for i in w if pr[i].max()>.7])
def loc(name,ww):
    k=((ww-ww.mean(1,True))/ww.std(1,keepdim=True)).pow(4).mean(1); mx=ww.abs().max(1)[0]; me=ww.mean(1)/ww.std(1)*ww.shape[1]**.5
    for n,v in(('kurt',k),('max',mx),('meanT',me)):
        z=(v-v.median())/((v-v.median()).abs().median()*1.48); o=z.abs().argsort(descending=True)[:4]; print(name,n,'med %.3f'%v.median(),[(int(i),round(float(v[i]),2),round(float(z[i]),1)) for i in o])
for i in(0,3,6,9):
    W=m.f[i].weight; b=1/W[0].numel()**.5; print('conv',i,'frac beyond init bound %.3f'%(W.abs()>b).float().mean(),'std/init %.2f'%(W.std()/(b/3**.5))); loc('out%d'%i,W.flatten(1)); 
    if i: loc('in%d'%i,W.transpose(0,1).flatten(1))
loc('fcrow',m.fc.weight); loc('fccol',m.fc.weight.T)
for n in(1,4,7,10):
    b=m.f[n]
    o=[]
    for nm in('weight','bias'):
        P=getattr(b,nm); s=P.clone(); P.fill_(float(s.mean())); r=f(); o.append((nm,round(acc(r),3),round(ce(r),3))); P.copy_(s)
    print('BN',n,'flattened',o)
for n,b in((0,1),(3,4),(6,7),(9,10)):
    # recalibrate BN on diag in this layer only
    h=torch.from_numpy(np.asarray(x)).unsqueeze(1)*5
    for l in m.f[:n+1]: h=l(h)
    B=m.f[b]; a,v=B.running_mean.clone(),B.running_var.clone(); B.running_mean.copy_(h.mean((0,2)));B.running_var.copy_(h.var((0,2))); r=f(); print('recal',b,round(acc(r),3),round(ce(r),3)); B.running_mean.copy_(a);B.running_var.copy_(v)
for k in range(10):
    s=m.fc.weight[k].clone(); o=[]
    for g in(.7,.85,1.15,1.3): m.fc.weight[k]=s*g; r=f(); o.append((round(acc(r),3),round(ce(r),3)))
    m.fc.weight[k]=s; print('row scale',k,o)

import torch,numpy as np,model
torch.set_grad_enabled(False); np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=model.load(); x,y,c,t=model.diag(); y=np.asarray(y); x=np.asarray(x); names=[l.strip() for l in open('columns.txt')]
def mar(z): l=model.forward(m,z.astype('float32')).numpy(); return l[:,1]-l[:,0]
s=mar(x); p=1/(1+np.exp(-s)); acc=lambda s:((s>0)==y).mean()
auc=lambda s:(np.argsort(np.argsort(s))[y==1].sum()-(y==1).sum()*((y==1).sum()-1)/2)/((y==1).sum()*(y==0).sum())
print('auc',auc(s),'NLL',-np.log(np.where(y==1,p,1-p)).mean(),'meanp',p.mean(),y.mean())
print('shift acc',[(d,round(acc(s+d),3)) for d in np.arange(-1.5,1.6,.25)])
for lo,hi in [(-9,-2),(-2,-1),(-1,-.5),(-.5,0),(0,.5),(.5,1),(1,2),(2,4),(4,20)]:
    k=(s>lo)&(s<=hi); print(lo,hi,k.sum(),'p',p[k].mean(),'y',y[k].mean())
print('== group residuals (y-p), |z|>1.5')
for j in range(63):
    if len(np.unique(x[:,j]))==2: ks=[('=1',x[:,j]>.5)]
    else: q=np.quantile(x[:,j],[.2,.8]); ks=[('lo',x[:,j]<=q[0]),('hi',x[:,j]>=q[1])]
    for n,k in ks:
        if k.sum()<3 or k.all(): continue
        z=(y-p)[k].sum()/np.sqrt((p*(1-p))[k].sum())
        if abs(z)>1.5: print(f'{names[j]}{n} n={k.sum()} acc={((s>0)==y)[k].mean():.2f} y={y[k].mean():.2f} pred={(s>0)[k].mean():.2f} p={p[k].mean():.2f} z={z:+.1f}')
print('== sweeps: mean margin, yes-rate, acc')
for j in [0,51,52,53,54,58,59,60,61,62]:
    r=[]
    for v in [-3,-2,-1.09,-.5,0,.5,1,2,3,5]:
        q=x.copy(); q[:,j]=v; r.append(f'{mar(q).mean():+.2f}/{acc(mar(q)):.2f}/{auc(mar(q)):.2f}')
    print(names[j],r)
print('== single toggles 0->1 mean effect')
e=[]
for j in range(63):
    if x[:,j].min()>=0 and x[:,j].max()<=1:
        a=x.copy();a[:,j]=0;b=x.copy();b[:,j]=1; d=mar(b)-mar(a); e.append((abs(d.mean()),d.mean(),d.std(),names[j]))
for q in sorted(e,reverse=True)[:14]: print(q)
W=m.l1.weight.numpy(); out=(m.out.weight[1]-m.out.weight[0]).numpy()
print('l1 col max|w|/std',sorted([(round(float(np.abs(W[:,j]).max()),3),names[j]) for j in range(63)],reverse=True)[:8])
print('out diff mean',out.mean(),'bias',m.out.bias.numpy(),'antisym',np.corrcoef(*m.out.weight.numpy())[0,1])
u,sv,vt=np.linalg.svd(W); 
print('top right sv columns');
for i in range(4): o=np.argsort(-abs(vt[i]))[:7]; print(i,round(sv[i],2),[(names[k],round(float(vt[i,k]),2)) for k in o])

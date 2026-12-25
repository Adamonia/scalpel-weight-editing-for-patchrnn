import torch,numpy as np,model
torch.set_grad_enabled(False); np.set_printoptions(precision=3,suppress=True,linewidth=170)
F=torch.relu
m=model.load(); x,y,c,t=model.diag(); y=np.asarray(y); x=np.asarray(x); names=[l.strip() for l in open('columns.txt')]
def mar(z): l=model.forward(m,z.astype('float32')).numpy(); return l[:,1]-l[:,0]
s=mar(x); A=((s>0)==y).mean()
auc=lambda s:(np.argsort(np.argsort(s))[y==1].sum()-(y==1).sum()*((y==1).sum()-1)/2)/((y==1).sum()*(y==0).sum())
W=m.l1.weight.numpy(); lim=1/63**.5; l2=1/128**.5
print('frac |w|>init limit per l1 col (excess):'); ex=np.clip(np.abs(W)-lim,0,None)
for j in np.argsort(-np.linalg.norm(ex,axis=0)): print(f'{names[j]}:{(ex[:,j]>0).mean():.2f}/{np.linalg.norm(ex[:,j]):.2f}',end='  ')
print()
for n in ['l1','l2','l3','out']:
    l=getattr(m,n); w=l.weight.numpy(); L=lim if n=='l1' else l2; e=np.clip(np.abs(w)-L,0,None)
    print(n,'excess frac',(e>0).mean(),'rows',np.sort((e>0).mean(1))[-5:],np.argsort((e>0).mean(1))[-5:],'max row exc',np.sort(np.linalg.norm(e,axis=1))[-5:],'bias max/limit',np.abs(l.bias.numpy()).max()/L)
h0=torch.tensor(x)
h1=F(m.l1(h0));h2=F(m.l2(h1));h3=F(m.l3(h2)); hs=[h1,h2,h3]
rest=[lambda h:m.out(F(m.l3(F(m.l2(h))))),lambda h:m.out(F(m.l3(h))),lambda h:m.out(h)]
for i in range(3):
    r=[]
    for k in range(128):
        h=hs[i].clone();h[:,k]=0;l=rest[i](h).numpy();q=l[:,1]-l[:,0]; r.append((round(((q>0)==y).mean()-A,3),round(auc(q),4),round(float(np.abs(q-s).mean()),2),k))
    r.sort(); print('ablate layer',i+1,'worst',r[:3],'best',r[-5:],'largest effect',sorted(r,key=lambda a:-a[2])[:5])
    H=hs[i].numpy(); k=np.argsort(-(H.max(0)/(H.std(0)+1e-6)))[:4]; print('   peaky units',[(int(a),round(float(H[:,a].max()),2),int((H[:,a]>0).sum())) for a in k])
# pair toggles: interactions
bi=[j for j in range(63) if x[:,j].min()>=0 and x[:,j].max()<=1]
sub=x[::6].copy(); sb=mar(sub); one={}
def tog(js): z=sub.copy(); z[:,js]=1; return mar(z)-sb
for j in bi: one[j]=tog([j])
P=[]
for a in range(len(bi)):
    for b in range(a+1,len(bi)):
        i,j=bi[a],bi[b]; d=tog([i,j]); P.append((abs((d-one[i]-one[j]).mean()),(d-one[i]-one[j]).mean(),d.mean(),names[i],names[j]))
P.sort(reverse=True); print('pair interactions',*P[:8],sep='\n'); P.sort(key=lambda p:-abs(p[2])); print('pair total',*P[:6],sep='\n')
for eps in (3,4,5):
  E=[]
  for j in (0,51,52,53,54,58,59,60,61,62):
    z=sub.copy(); z[:,j]=eps; z2=sub.copy(); z2[:,j]=-eps; E.append((names[j],round(float((mar(z)-sb).mean()),2),round(float((mar(z2)-sb).mean()),2)))
  print(eps,E)

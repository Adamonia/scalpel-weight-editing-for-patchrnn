import torch,numpy as np,model as M
X,y,c,t=M.diag();y=np.array(y);Z=torch.load("feat.pt")
w=torch.load("weights.pt",weights_only=True,mmap=True);W=w["out.weight"].float();b=w["out.bias"].float();nr=W.norm(dim=1);lo=(nr<0.785);print(lo.sum())
srt=nr.sort().values;g=srt[1:]-srt[:-1];print("largest gaps mid",[(round(float(srt[i]),3),i+1,round(float(g[i]),4)) for i in range(80,115) if g[i]>.0015])
cl=np.unique(y)
def met(O):
  p=O.argmax(1).numpy();C=np.zeros((193,193));np.add.at(C,(y,p),1);tp=np.diag(C);s=C.sum(1);q=C.sum(0);n=len(y)
  r=(tp/np.maximum(s,1))[s>0].mean();u=(s+q)>0;f=(2*tp[u]/(s+q)[u]).mean();mcc=(tp.sum()*n-(s*q).sum())/np.sqrt((n*n-(q*q).sum())*(n*n-(s*s).sum()))
  L=lo.numpy()[y];return [tp.sum()/n,r,f,mcc,(p==y)[L].mean(),(p==y)[~L].mean(),(p==138)[y==138].mean(),(p==137)[y==137].mean()]
R=[]
d=lo.float()[:,None]
mu=[W[lo].mean(0),W[~lo].mean(0)]
for ce in [0,.5,1]:
  for tau in [0,1,1.5,2]:
    for s in [1,1.2,1.4]:
      for a in [0,.5,1,1.5]:
        V=W-ce*(d*mu[0]+(1-d)*mu[1]); V=V*(.8/nr[:,None])**tau*(1+(s-1)*d)
        r=met(Z@V.T+b+a*lo.float());R.append((ce,tau,s,a,*r))
R=np.array(R);k=R[:,4:8].mean(1);np.set_printoptions(suppress=True,linewidth=150)
print("ce tau s a | acc bal f1 mcc | low high r138 r137");print(R[0].round(3));print(R[k.argsort()[::-1][:25]].round(3))
print("one-factor");print(R[((R[:,0]>0).astype(int)+(R[:,1]>0)+(R[:,2]>1)+(R[:,3]>0))==1].round(3))

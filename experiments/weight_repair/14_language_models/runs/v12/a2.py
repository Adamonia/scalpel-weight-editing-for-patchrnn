from model import *
np.set_printoptions(precision=3,suppress=True,linewidth=180)
m=load();x,y,c,t=diag();y=np.array(y)
W=m.out.weight.detach().numpy();d=W[1]-W[0]
print("row norms",np.linalg.norm(W,axis=1),"mean",W.mean(1),"cos",W[0]@W[1]/np.prod(np.linalg.norm(W,axis=1)),"sum rows max",abs(W.sum(0)).max(),"bias",m.out.bias.detach().numpy())
with torch.no_grad():
    X=torch.from_numpy(x);h1=F.relu(m.l1(X));h2=F.relu(m.l2(h1));h3=F.relu(m.l3(h2)).numpy();L=forward(m,x).numpy()
    print("logits mean by class",L[y==0].mean(0),L[y==1].mean(0),"zero-input logits",forward(m,np.zeros((1,63),'f')).numpy())
    s=L[:,1]-L[:,0];pp=1/(1+np.exp(-s));print("mean p",pp[y==0].mean(),pp[y==1].mean(),"NLL balanced",np.log1p(np.exp(-np.where(y==1,s,-s))).mean())
    C=h3*d;cb=C.mean(0);o=np.argsort(cb);print("contrib",o[:8],cb[o[:8]],o[-8:],cb[o[-8:]])
    # prior-weighted calibration, 11% positives
    w=np.where(y==1,.117/(y==1).mean(),.883/(y==0).mean())
    best=min(((w*np.log1p(np.exp(-np.where(y==1,a*s+b,-(a*s+b))))).mean(),a,b) for a in np.arange(.1,1.6,.05) for b in np.arange(-3,8,.25));print("prior-weighted: NLL now",(w*np.log1p(np.exp(-np.where(y==1,s,-s)))).mean(),"best a,b",best)
    best=min(((np.log1p(np.exp(-np.where(y==1,a*s+b,-(a*s+b))))).mean(),a,b) for a in np.arange(.1,1.6,.05) for b in np.arange(-3,8,.25));print("balanced best",best)

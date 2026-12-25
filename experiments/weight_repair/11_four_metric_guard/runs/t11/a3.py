exec(open('a2.py').read().split("names=open")[0])
W=m.l1.weight.detach().numpy().copy()
def run(xx):
    zz=forward(m,xx).detach();dd=(zz[:,1]-zz[:,0]).numpy();r=met((dd>0).astype(int));return (round(float(r['acc']),3),round(float(r['bacc']),3),int(r['tp']),int(r['fp'])),round(float(auc(dd)),3),round(float(np.median(dd)),2),round(loss(zz),3)
def loss(z): return float(F.cross_entropy(z,torch.from_numpy(y).long()))
for v in (-1.09,-0.5,0,0.5):
    xx=x.copy();xx[:,51]=v;print(v,run(xx))
for i in (44,41,42):
    xx=x.copy();xx[:,51]=0;xx[:,i]=0;print(i,run(xx), x[:,i].mean())
    col=W[:,i];print(" col norm",np.linalg.norm(col),np.sort(np.abs(col))[-8:])
c=np.linalg.norm(W,axis=0);print(np.round(np.sort(c),2))
for i in (51,44,42,26):
    print(i,np.round(np.sort(W[:,i])[:6],3),np.round(np.sort(W[:,i])[-6:],3))

from model import *
import copy
np.set_printoptions(precision=3,suppress=True,linewidth=220)
m=load();x,y,cn,t=diag();x=np.asarray(x);y=np.asarray(y)
# weights structure: SVD, duplicate rows, column norms, quantisation, outliers
for i in (0,3,6,9,None):
    W=(m.fc if i is None else m.f[i]).weight.detach();R=W.reshape(W.shape[0],-1)
    s=torch.linalg.svdvals(R).numpy();c=torch.nn.functional.cosine_similarity(R[:,None],R[None],dim=2).fill_diagonal_(0).numpy()
    z=((R-R.mean())/R.std());print(i,'sv',s[:5],s[-4:],'cos ext',c.min(),c.max(),np.unravel_index(c.argmax(),c.shape),'uniq',len(torch.unique(W))/W.numel(),'kurt %.2f'%((z**4).mean()),'top|z|',z.abs().flatten().topk(4)[0].numpy())
    if i!=0:
        cn_=(W.norm(dim=0) if i is None else W.pow(2).sum((0,2)).sqrt()).numpy();q=cn_.argsort();print('   col norm lo',cn_[q[:5]],q[:5],'med',np.median(cn_),'hi',cn_[q[-5:]],q[-5:])
    if W.dim()==3: print('   rms per tap',W.pow(2).mean((0,1)).sqrt().numpy())
# BN stats vs data after input gain
def stats(h,tag):
    with torch.no_grad():
        for i,l in enumerate(m.f):
            if isinstance(l,nn.BatchNorm1d):
                mu=h.mean((0,2));va=h.var((0,2));dz=((mu-l.running_mean)/l.running_var.sqrt()).numpy();r=(va/l.running_var).numpy()
                print(tag,'BN',i,'dz',np.quantile(dz,[0,.05,.5,.95,1]),'ratio',np.quantile(r,[0,.05,.25,.5,.75,.95,1]),'lo',r.argsort()[:3],'hi',r.argsort()[-3:])
                if i==1:
                    W=m.f[0].weight.detach()[:,0].numpy();f=np.abs(np.fft.rfft(W,320,axis=1)).argmax(1)*25;o=f.argsort();print('  ratio by filter Hz',list(zip(f[o].tolist(),r[o].round(3).tolist())))
            h=l(h)
X=torch.from_numpy(x).unsqueeze(1)*5
stats(X,'raw');stats(X*3.2,'x3.2');stats(X/X.std(2,keepdim=True)*.25,'rmsnorm')
rms=x.std(1);print('log10 rms hist',np.histogram(np.log10(rms),12))
b=x.reshape(300,20,256).std(2);print('energy env mean',(b/b.max(1,keepdims=True)).mean(0));print('DC',np.abs(x.mean(1)).max(),'zeros frac',(x==0).mean())

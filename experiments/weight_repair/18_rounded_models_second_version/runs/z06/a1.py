import torch,model as M,numpy as np
torch.set_grad_enabled(False)
m=M.load();x,y,c,t=M.diag();y=np.asarray(y);print(np.shape(x),c[:5],np.bincount(y,minlength=100))
def ev(m):
    o=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,len(x),50)]);p=o.argmax(1).numpy();return (p==y).mean(),np.bincount(p,minlength=100).max(),float(o.logsumexp(1).mean())
print('5bit',ev(m));s=M.stored
M.stored=lambda w,bits=5:w;print('float',ev(m))
M.stored=lambda w,bits=8:s(w,8);print('8bit',ev(m));M.stored=s
for n,p in m.named_parameters():
    if p.dim()>1:
        q=s(p);r=p.flatten(1).abs().amax(1);r2=p.transpose(0,1).flatten(1).abs().amax(1);k=p.flatten().abs().topk(5).values
        print(n,tuple(p.shape),'min %.3f max %.3f std %.4f sqnr %.1f'%(p.min(),p.max(),p.std(),10*torch.log10(p.pow(2).mean()/(p-q).pow(2).mean())),'out med/max %.3f %.3f #%d'%(r.median(),r.max(),r.argmax()),'in %.3f %.3f #%d'%(r2.median(),r2.max(),r2.argmax()),'top',[round(v,2) for v in k.tolist()],'deadrows',int((q.flatten(1).abs().amax(1)==0).sum()),'uniq',len(p.unique()) )
    elif p.dim()==1: print('   ',n,'min %.3g med %.3g max %.3g'%(p.min(),p.median(),p.max()))
for n,b in m.named_buffers():
    if b.dim(): print('   ',n,'min %.3g med %.3g max %.3g'%(b.min(),b.median(),b.max()))

import torch,numpy as np,json
import model as M
np.set_printoptions(precision=3,suppress=True,linewidth=200)
m=M.load(); x,y,c,_=M.diag(); y=torch.as_tensor(y).long()
with torch.no_grad(): L=M.forward(m,x)
def met(l,y=y):
    p=l.argmax(1);cm=torch.zeros(10,10)
    for a,b in zip(y,p): cm[a,b]+=1
    r=cm.diag()/cm.sum(1);f=2*cm.diag()/(cm.sum(0)+cm.sum(1))
    return 'acc %.3f bal %.3f f1 %.3f'%((p==y).float().mean(),r.mean(),f.mean()),r.numpy()
def match(L,T=1.):
    # offsets d such that the mean softmax equals the class share (no per-sample label used)
    d=torch.zeros(10)
    for _ in range(500): d+=torch.log(torch.full((10,),.1)/torch.softmax(L/T+d,1).mean(0))
    return (d-d.mean())*T
bn=torch.tensor([.246,.426,.051,.027,.034,.006,.018,.116,.020,.055]); dbn=-torch.log(bn.clamp_min(.015)/bn.clamp_min(.015).sum()); dbn-=dbn.mean()
print('BN-prior offsets',dbn.numpy(),*met(L+dbn))
for T in (1,1.5,2):
    d=match(L,T); print('match T',T,d.numpy(),'implied prior',torch.softmax(-d,0).numpy(),*met(L+d)); print('   avg with BN',*met(L+(d+dbn)/2))
# honest split-half check: offsets from one half, metrics on the other
g=torch.Generator().manual_seed(1);a=[];b=[];z=[]
for _ in range(30):
    q=torch.randperm(300,generator=g);i,j=q[:150],q[150:]
    acc=lambda l:(l.argmax(1)==y[j]).float().mean().item()
    z.append(acc(L[j]));a.append(acc(L[j]+match(L[i])));b.append(acc(L[j]+dbn))
print('split-half none %.3f match %.3f bn %.3f'%(np.mean(z),np.mean(a),np.mean(b)))
d=match(L)
for n,v in (('e_match',d),('e_bn',dbn),('e_avg',(d+dbn)/2)):
    json.dump([{"op":"vector","name":"fc.bias","axis":0,"mode":"add","values":[round(float(t),4) for t in v]}],open(n+'.json','w'))
# balanced batch-norm recalibration as an extra candidate
m2=M.load()
for blk in range(3):
    for nm in ('b1','b2'):
        mod=getattr(m2.body[blk],nm);h={}
        k=mod.register_forward_hook(lambda s,i,o:h.__setitem__('i',i[0]))
        with torch.no_grad(): M.forward(m2,x)
        k.remove(); i=h['i']; mod.running_mean.copy_(i.mean((0,2,3)));mod.running_var.copy_(i.var((0,2,3)))
with torch.no_grad(): L2=M.forward(m2,x)
print('BN recal',*met(L2)); print('BN recal+match',match(L2).numpy(),*met(L2+match(L2)))

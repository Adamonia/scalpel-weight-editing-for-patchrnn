import torch,numpy as np
import model as M
np.set_printoptions(precision=2,suppress=True,linewidth=190)
m=M.load(); x,y,_,_=M.diag(); y=np.asarray(y)
with torch.no_grad(): h=m.f(torch.tensor(np.asarray(x)*5,dtype=torch.float32).unsqueeze(1)); lo=M.forward(m,x).numpy()
F=(h.mean(2)+h.max(2)[0]).numpy(); W=m.fc.weight.detach().numpy()
C=np.stack([F[y==c].mean(0) for c in range(10)]); D=C-C.mean(0); sd=np.sqrt(np.mean([F[y==c].var(0) for c in range(10)],0))
cs=lambda A,B:(A/np.linalg.norm(A,axis=1,keepdims=True))@(B/np.linalg.norm(B,axis=1,keepdims=True)).T
print('cos head vs class mean dev'); print(cs(W*sd,D/sd))
P=np.exp(lo-lo.max(1,keepdims=True)); P/=P.sum(1,keepdims=True); e=lo.argmax(1)!=y
print('confident errors',sorted([(round(float(P[i].max()),2),int(y[i]),int(lo[i].argmax())) for i in np.where(e)[0]])[-10:])
print('true prob on errors',np.median(P[np.where(e)[0],y[e]]),'top2 acc',np.mean([y[i] in np.argsort(-lo[i])[:2] for i in range(300)]))
c=P.max(1); print('calib',[(c[q].mean().round(2),(~e)[q].mean().round(2)) for q in np.array_split(np.argsort(c),5)])
print('mean prob per class',P.mean(0),'freq',np.bincount(y,minlength=10)/300)
for i in (1,4,7,10):
    b=m.f[i]; z=lambda v:((v-v.mean())/v.std()).abs().max().item(); print(i,'gamma max z %.1f beta max z %.1f logvar max z %.1f'%(z(b.weight.detach()),z(b.bias.detach()),z(b.running_var.log())))

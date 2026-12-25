import torch,model,numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=170)
m=model.load();x,y,c,_=model.diag();y=torch.tensor(np.asarray(y))
print('x',x.dtype,x.mean(),x.std(),np.abs(x).max(),'nan',np.isnan(x).sum())
A={}
for i,l in enumerate(m.f): l.register_forward_hook(lambda s,a,o,i=i:A.__setitem__(i,(a[0],o)))
m.fc.register_forward_hook(lambda s,a,o:A.__setitem__('fc',(a[0],o)))
with torch.no_grad(): l=model.forward(m,x)
for i in (1,4,7,10):
    a=A[i][0];b=m.f[i];mu=a.mean((0,2));v=a.var((0,2))
    z=(mu-b.running_mean)/b.running_var.sqrt();r=v/b.running_var
    print('BN',i,'z-shift mean %.3f std %.3f'%(z.mean(),z.std()),'var ratio med %.3f'%r.median());print(' z',z.numpy());print(' r',r.numpy())
    print(' dead',(A[i+1][1].amax((0,2))==0).sum().item())
for i in (0,3,6,9):
    w=m.f[i].weight.detach();print('conv',i,'out norms',w.flatten(1).norm(dim=1).numpy());print(' in norms',w.transpose(0,1).flatten(1).norm(dim=1).numpy());print(' tap norms',w.transpose(0,2).flatten(1).norm(dim=1).numpy())
    print(' sv',torch.linalg.svdvals(w.flatten(1))[:8].numpy())
W=m.fc.weight.detach();print('fc rows',W.norm(dim=1).numpy(),'bias',m.fc.bias.detach().numpy());print('fc cols',W.norm(dim=0).numpy())
# BN recalibration with batch stats, layer subsets
import copy
def recal(layers):
    q=copy.deepcopy(m)
    for i in layers:
        q.f[i].train();q.f[i].momentum=1.0
        with torch.no_grad(): model.forward(q,x)
        q.f[i].eval()
    with torch.no_grad(): return (model.forward(q,x).argmax(1)==y).float().mean().item()
for L in ([1],[4],[7],[10],[1,4],[1,4,7],[1,4,7,10],[4,7,10],[7,10]): print(L,recal(L))

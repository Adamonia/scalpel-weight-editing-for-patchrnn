from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=170)
x,y,c,t=diag();x=np.asarray(x);y=np.asarray(y);m=load();torch.set_grad_enabled(False)
tt=np.arange(5120)/8000
def bc(X):
    with torch.no_grad(): p=forward(m,X.astype('f')).argmax(1).numpy()
    return np.bincount(p,minlength=10),(p==y).mean().round(2)
# feature analysis, BN adapted on all layers: class means vs fc weights
with torch.no_grad():
    for i in (1,4,7,10): h=m.f[:i](torch.from_numpy(x).unsqueeze(1)*5);m.f[i].running_mean.copy_(h.mean((0,2)));m.f[i].running_var.copy_(h.var((0,2)))
    h=m.f(torch.from_numpy(x).unsqueeze(1)*5);f=(h.mean(2)+h.max(2)[0]);W=m.fc.weight
M=torch.stack([f[y==k].mean(0) for k in range(10)]);M=(M-M.mean(0))/f.std(0)
Wc=(W-W.mean(0))*f.std(0)
print('cos(class mean_i, fc_j)');print((F.normalize(M,dim=1)@F.normalize(Wc,dim=1).T).numpy())
print('fc row cos');print((F.normalize(W-W.mean(0),dim=1)@F.normalize(W-W.mean(0),dim=1).T).detach().numpy())
print('adapted mean logits',m.fc(f).mean(0).detach().numpy())
lo=m.fc(f).detach();l2=lo-lo.mean(0);print('logit centred acc',(l2.argmax(1).numpy()==y).mean(),F.cross_entropy(l2,torch.tensor(y)).item())
z=(f-f.mean(0))/f.std(0);acc=0
for i in range(300):
    k=np.arange(300)!=i;acc+=int(np.argmin([((z[i]-z[(y==q)&k].mean(0))**2).sum().item() for q in range(10)])==y[i])
print('nearest-class-mean LOO acc on features (diagnostic only)',acc/300)

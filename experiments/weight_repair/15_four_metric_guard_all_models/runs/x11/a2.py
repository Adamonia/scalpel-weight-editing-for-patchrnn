from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=3,suppress=True,linewidth=200)
x,y,c,_=diag();x=np.asarray(x);y=np.asarray(y);X=torch.from_numpy(x).unsqueeze(1)*5
s=x.std(1);print('input rms quantiles',np.quantile(s,[0,.1,.25,.5,.75,.9,1]),'absmax',np.quantile(abs(x).max(1),[0,.1,.5,.9,1]))
print('per class rms',[round(float(s[y==k].mean()),3) for k in range(10)])
def run(m,t):
    h=X;R=[]
    for l in m.f:
        if isinstance(l,nn.BatchNorm1d):
            r=(h.var((0,2))/l.running_var);d=((h.mean((0,2))-l.running_mean)/l.running_var.sqrt())
            R.append((round(r.median().item(),3),round((r.log().std()).item(),3),round(d.abs().mean().item(),3)))
        h=l(h)
    p=m.fc(h.mean(2)+h.max(2)[0]).argmax(1).numpy()
    print(t,'acc %.3f'%(p==y).mean(),'BN(var ratio,logsd,|dmean|)',R,'pred',np.bincount(p,minlength=10))
    return p
m=load();v0=m.f[1].running_var.clone()
hv=m.f[0](X).var((0,2));print('ratio stored/meas',(v0/hv).numpy())
for k in (1,2,4,6,8,9,10,11,12,14,16,20,25):
    m.f[1].running_var.copy_(v0/k);p=run(m,'BN1 var/%g'%k)
m.f[1].running_var.copy_(hv);p=run(m,'measured')
# accuracy vs loudness, original
m=load();p=run(m,'orig');q=np.argsort(s);print('acc by loudness quintile',[round(float((p==y)[i].mean()),2) for i in np.array_split(q,5)])
# input-gain equivalence on BN1 only: sd per-channel weights
w=m.f[0].weight[:,0];S=np.abs(np.fft.rfft(x,axis=1))**2;W=np.abs(np.fft.rfft(w.numpy(),n=5120,axis=1))**2
e=(W*S.mean(0)).sum(1);e0=v0.numpy()/e;print('stored var / spectrum-predicted, rel',e0/np.median(e0))

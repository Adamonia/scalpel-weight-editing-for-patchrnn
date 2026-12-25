from model import *
import copy
m=load();x,y,names,t=diag();X=torch.from_numpy(x);Y=torch.from_numpy(y)
def stats(g,mm=m):
    h=X.unsqueeze(1)*g
    with torch.no_grad():
        for i,l in enumerate(mm.f):
            if i in(1,4,7,10):
                mu=h.mean((0,2));va=h.var((0,2));q=va/l.running_var;z=(mu-l.running_mean)/l.running_var.sqrt()
                c=np.corrcoef(va.numpy(),l.running_var.numpy())[0,1];cm=np.corrcoef(mu.numpy(),l.running_mean.numpy())[0,1]
                print(" g",g,"BN",i,"q med %.3g q10 %.3g q90 %.3g |z| med %.3g max %.3g corrvar %.3f corrmean %.3f"%(q.median(),q.quantile(.1),q.quantile(.9),z.abs().median(),z.abs().max(),c,cm))
            h=l(h)
for g in (5,15,20): stats(g)
for n in ["f.0.weight","f.3.weight","f.6.weight","f.9.weight","fc.weight"]:
    w=m.state_dict()[n];s=w.std()
    r=w.reshape(w.shape[0],-1)
    print(n,"max|w|/std",(w.abs().max()/s).item(),"kurt",(((w-w.mean())/s)**4).mean().item())
    u=F.normalize(r,dim=1);C=(u@u.T).fill_diagonal_(0);print("  max cos",C.abs().max().item(),"sv",torch.linalg.svdvals(r)[:6].numpy().round(3))
    print("  rowmean/std top",np.sort((r.mean(1)/s).numpy())[[0,1,-2,-1]].round(2))
W=m.f[0].weight[:,0].detach();P=np.abs(np.fft.rfft(W.numpy(),512))
print("peak freq",(P.argmax(1)*8000/512).astype(int))

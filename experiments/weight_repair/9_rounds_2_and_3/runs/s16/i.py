from model import *
m=load();x,y,names,t=diag();X=torch.from_numpy(x)
for g in (5,15):
  h=X.unsqueeze(1)*g
  with torch.no_grad():
    for i,l in enumerate(m.f):
        if i in (3,6,9):
            A=l.weight.sum(2).numpy();b=m.f[i+1].running_mean.numpy()-l.bias.numpy();mu=h.mean((0,2)).numpy()
            res=b-A@mu; sol=np.linalg.lstsq(A,b,rcond=None)[0]
            print("g",g,"conv",i,"resid rms %.3g of %.3g; lsq resid %.3g corr(implied,data) %.3f"%(res.std(),b.std(),(b-A@sol).std(),np.corrcoef(sol,mu)[0,1]))
            d=(sol-mu)/h.std((0,2)).numpy();o=np.argsort(-np.abs(d))[:5];print("   ",[(int(j),round(float(mu[j]),2),round(float(sol[j]),2)) for j in o])
        h=l(h)

from model import *
import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
x,y,_,_=diag();X=torch.from_numpy(np.asarray(x)).unsqueeze(1)*5
fig,ax=plt.subplots(4,3,figsize=(15,16))
for fix in (False,True):
    m=load();h=X;k=0
    with torch.no_grad():
        if fix: m.f[1].running_var.mul_(0.09)
        for i,l in enumerate(m.f):
            if isinstance(l,nn.BatchNorm1d):
                mu=h.mean((0,2)).numpy();v=h.var((0,2)).numpy();rm=l.running_mean.numpy();rv=l.running_var.numpy()
                if fix:
                    ax[k,0].scatter(rm,mu,s=8);ax[k,0].set_title(f"BN{i} mean: stored vs obs");ax[k,1].scatter(rv,v,s=8);ax[k,1].set_title("var")
                    W=m.f[i-1].weight.flatten(1);ax[k,2].scatter(W.norm(dim=1),W.mean(1),s=8);ax[k,2].set_title("row norm vs row mean")
                    print(i,"corr mean",np.corrcoef(rm,mu)[0,1],"var",np.corrcoef(rv,v)[0,1])
                    z=(mu-rm)/np.sqrt(rv);j=np.argsort(-np.abs(z))[:8];print([(int(a),round(float(z[a]),2),round(float(v[a]/rv[a]),2)) for a in j])
                k+=1
            h=l(h)
plt.tight_layout();plt.savefig("bn.png",dpi=60)

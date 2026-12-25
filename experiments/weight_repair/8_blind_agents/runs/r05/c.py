from model import *
import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
m=load();x,y,c,t=diag()
print(x.mean(),x.std(),x.min(),x.max())
W0=m.l[0].weight.detach().numpy().reshape(512,32,33)
fig,ax=plt.subplots(3,4,figsize=(14,10))
ax=ax.ravel()
for a,(n,v) in zip(ax,[("xmean",x.mean(0)),("xstd",x.std(0)),("colnorm",np.sqrt((W0**2).sum(0))),("colmean",W0.mean(0))]+[(str(i),W0[i]) for i in range(8)]):
    a.imshow(v,aspect="auto");a.set_title(n)
plt.tight_layout();plt.savefig("w0.png",dpi=80)
for i,l in enumerate(m.l):
    W=l.weight.detach().numpy()
    k=((W-W.mean())**4).mean()/W.var()**2
    mr=W.mean(1);mc=W.mean(0)
    print(i,"kurt %.2f zeros %d uniq %.4f rowmean z %.1f colmean z %.1f max %.3f min %.3f posfrac %.3f"%(k,(W==0).sum(),len(np.unique(W))/W.size,np.abs(mr-mr.mean()).max()/mr.std(),np.abs(mc-mc.mean()).max()/mc.std(),W.max(),W.min(),(W>0).mean()))

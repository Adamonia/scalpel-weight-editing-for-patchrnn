from model import *
import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
x,y,c,t=diag();m=load();w=m.l[0].weight.detach()
fig,a=plt.subplots(2,4,figsize=(16,8))
for ax,(n,v) in zip(a.flat,[("colnorm",w.norm(dim=0)),("colmean",w.mean(0)),("xmean",x.mean(0)),("xstd",x.std(0)),("x0",x[0]),("x1",x[1])]):
    im=ax.imshow(np.asarray(v).reshape(32,33));ax.set_title(n);fig.colorbar(im,ax=ax)
u,s,vt=torch.linalg.svd(w,full_matrices=False)
a[1,2].imshow(vt[0].reshape(32,33));a[1,3].imshow(vt[1].reshape(32,33));plt.tight_layout();plt.savefig("c.png",dpi=80)

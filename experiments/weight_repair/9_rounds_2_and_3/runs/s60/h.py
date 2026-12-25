from model import *
import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
m=load();x,y,cn,t=diag()
W=m.l[0].weight.detach();X=torch.from_numpy(np.asarray(x))
fig,a=plt.subplots(2,4,figsize=(14,7))
U,S,V=torch.linalg.svd(W,full_matrices=False)
ims=[W.norm(dim=0),W.mean(0),X.mean(0),X.std(0),V[0],V[1],V[2],V[3]]
for ax,i in zip(a.flat,ims): ax.imshow(i.reshape(32,33));
plt.tight_layout();plt.savefig("h.png",dpi=80)

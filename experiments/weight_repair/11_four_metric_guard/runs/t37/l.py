from model import *
m=load();x,y,c,t=diag();y=torch.from_numpy(np.asarray(y))
with torch.no_grad():
    W=m.nb[2].weight;o=W.clone();U,s,V=torch.linalg.svd(o,full_matrices=False)
    for f in [.75,1,1.25]:
        W.copy_(o);W[0]-=f*s[0]*U[0,0]*V[0];print("row0",f,(forward(m,x).argmax(1)==y).float().mean().item())
        W.copy_(o-f*s[0]*torch.outer(U[:,0],V[0]));print("comp",f,(forward(m,x).argmax(1)==y).float().mean().item())

import sys,torch,numpy as np
sys.path.insert(0,'/home/claude/runs8/s30')
import model as M
m=M.load()
x,y,names,_=M.diag(); y=np.asarray(y); xi=np.asarray(x)
X=M.FEATURES;E=M.EDGES
deg=torch.zeros(X.shape[0]).index_add_(0,E[1],torch.ones(E.shape[1])).numpy()
with torch.no_grad():
    Z=M.forward(m,np.arange(X.shape[0])).numpy()
    for c in range(3):
        print("class",c,"corr(logit,deg)",round(np.corrcoef(deg,Z[:,c])[0,1],3),"corr(logit,deg) diag-labelled nodes of this class",round(np.corrcoef(deg[xi[y==c]],Z[xi[y==c],c])[0,1],3))
    pred=Z[xi].argmax(1)
    for lo,hi in [(0,3),(3,6),(6,15),(15,1000)]:
        s=(deg[xi]>=lo)&(deg[xi]<hi); print("deg",lo,hi,"n",int(s.sum()),"acc",round(float((pred[s]==y[s]).mean()),3) if s.sum() else None)
    # scale neighbour paths
    def run(scales):
        h=X
        for i in range(3):
            o,n=m.own[i],m.nb[i]
            hh=o(h)+scales[i]*n(torch.zeros_like(h).index_add_(0,E[1],h[E[0]]))
            h=torch.relu(hh) if i<2 else hh
        return (h[xi].argmax(1).numpy()==y).mean()
    for s in [0,0.5,2.0]:
        print("nb scale all layers",s,run([s,s,s]), "layer-wise:", [round(run([s if j==i else 1 for j in range(3)]),3) for i in range(3)])

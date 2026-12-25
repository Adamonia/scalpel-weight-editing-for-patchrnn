import sys,torch,numpy as np
sys.path.insert(0,'/home/claude/runs8/s19')
import model as M
m=M.load(); x,y,names,text=M.diag(); x=torch.from_numpy(np.asarray(x,dtype=np.float32).reshape(300,-1)); y=np.asarray(y)
with torch.no_grad():
    t=x
    for l in m.l[:-1]: t=torch.relu(l(t))
R=t.numpy().astype(np.float64); W=m.l[-1].weight.detach().numpy().astype(np.float64)
mu=np.stack([R[y==c].mean(0) for c in range(10)]); g=R.mean(0)
D=mu-g
Wc=W-W.mean(0)
C=np.array([[np.dot(W[j],D[c])/np.linalg.norm(W[j])/np.linalg.norm(D[c]) for c in range(10)] for j in range(10)])
print('cos(out row j, centered class mean c) rows=j cols=c'); print(np.round(C,2))
# logit-level: mean margin of true class vs others
lo=R@W.T+m.l[-1].bias.detach().numpy()
print('mean logit true class per class', np.round([lo[y==c,c].mean() for c in range(10)],2))
print('mean top-other logit', np.round([np.sort(np.delete(lo[y==c],c,axis=1),axis=1)[:,-1].mean() for c in range(10)],2))
print('rep8 class mean norms',np.round(np.linalg.norm(mu,axis=1),2))
print('pairwise cos of class means (centered)')
Dn=D/np.linalg.norm(D,axis=1,keepdims=True); print(np.round(Dn@Dn.T,2))

import sys; sys.path.insert(0,'/home/claude/runs7/r18')
import torch,numpy as np,model as M
torch.set_num_threads(1)
m=M.load(); x,y,cn,t=M.diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
W8=m.l[8].weight.detach().numpy().astype(np.float64)
with torch.no_grad():
    h=torch.from_numpy(x).flatten(1)
    for l in m.l[:-1]: h=torch.relu(l(h))
    H=h.numpy().astype(np.float64)
mu=H.mean(0)
for c in range(10):
    d=H[y==c].mean(0)-mu
    cs=np.corrcoef(W8[c],d)[0,1]
    print('class',c,'corr(W8 row, class-mean diff) %.3f'%cs, 'proj %.2f'%(W8[c]@d/np.linalg.norm(d)/np.linalg.norm(W8[c])))
# column view: for each hidden unit, does W8 column agree with class-mean diff sign
C=np.array([H[y==c].mean(0)-mu for c in range(10)])  # 10 x 512
colcorr=[np.corrcoef(W8[:,j],C[:,j])[0,1] if C[:,j].std()>0 else 0 for j in range(512)]
colcorr=np.array(colcorr)
o=np.argsort(colcorr)
print('most negative col corr',o[:6].tolist(),np.round(colcorr[o[:6]],2))
print('most positive',o[-6:].tolist(),np.round(colcorr[o[-6:]],2))
print('median col corr %.3f'%np.median(colcorr))

import sys,torch,numpy as np
sys.path.insert(0,'/home/claude/runs8/s19')
import model as M
m=M.load()
for i,l in enumerate(m.l):
    W=l.weight.detach().numpy().astype(np.float64)
    s=np.linalg.svd(W,compute_uv=False)
    g=s[:-1]/np.maximum(s[1:],1e-12); k=np.argmax(g[:200])
    print(i,'sv idx 0,10,50,100,200,300,400,511:',np.round(s[[0,10,50,100,200,300,400,min(511,len(s)-1)]],3) if len(s)>400 else np.round(s,3)[:10],'| biggest gap at',k,round(g[k],2))
# duplicated activation patterns
x,y,names,text=M.diag(); x=torch.from_numpy(np.asarray(x,dtype=np.float32).reshape(300,-1))
with torch.no_grad():
    t=x
    for i,l in enumerate(m.l[:-1]):
        t=torch.relu(l(t)); A=t.numpy()
        A=A[:,A.std(0)>0]; A=(A-A.mean(0))/A.std(0); C=A.T@A/len(A); np.fill_diagonal(C,0)
        if np.abs(C).max()>0.9: print('layer',i,'dup activations', np.argwhere(np.abs(C)>0.9)[:5].tolist())
print('done')

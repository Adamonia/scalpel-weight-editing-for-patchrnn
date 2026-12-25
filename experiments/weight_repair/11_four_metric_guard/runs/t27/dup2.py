import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs11/t27')
import model as M
m=M.load();W=m.own[0].weight.detach().numpy();Wn=W/np.linalg.norm(W,axis=0,keepdims=True)
C=Wn.T@Wn;np.fill_diagonal(C,0)
F=M.FEATURES.numpy()
X=F[::7]
fc=np.corrcoef(X.T) if False else None
pairs=np.argwhere(np.triu(np.abs(C)>0.9))
print('n pairs',len(pairs))
nz=(F!=0).mean(0)
for a,b in pairs[:33]:
    cf=np.corrcoef(F[:,a],F[:,b])[0,1] if F[:,a].std()>0 and F[:,b].std()>0 else np.nan
    print(a,b,'wcos',round(C[a,b],3),'feat corr',round(cf,3),'nz',round(nz[a],3),round(nz[b],3),'wnorm',round(np.linalg.norm(W[:,a]),3),round(np.linalg.norm(W[:,b]),3))

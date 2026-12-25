import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs11/t27')
import model as M
m=M.load();sd=m.state_dict()
for k in ['own.0.weight','nb.0.weight','own.1.weight','nb.1.weight','own.2.weight','nb.2.weight']:
    W=sd[k].float().numpy()
    Wn=W/np.linalg.norm(W,axis=1,keepdims=True)
    C=Wn@Wn.T;np.fill_diagonal(C,0)
    i,j=np.unravel_index(np.argmax(np.abs(C)),C.shape)
    print(k,'rows max |cos|',round(C[i,j],3),(i,j),'pairs>0.9',int((np.abs(C)>0.9).sum()//2))
    Wc=W/np.linalg.norm(W,axis=0,keepdims=True)
    Cc=Wc.T@Wc;np.fill_diagonal(Cc,0)
    a,b=np.unravel_index(np.argmax(np.abs(Cc)),Cc.shape)
    print('   cols max |cos|',round(Cc[a,b],3),(a,b),'pairs>0.9',int((np.abs(Cc)>0.9).sum()//2))
# rank of the 64x64 + the relation own/nb in layer1
S=np.linalg.svd(sd['own.1.weight'].float().numpy(),compute_uv=False);print('own.1 sv',S.round(3))

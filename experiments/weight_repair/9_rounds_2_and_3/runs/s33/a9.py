import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs8/s33')
import model as M
from collections import Counter
m=M.load(); x,y,names,texts=M.diag(); y=np.array(y)
def acc(): 
    with torch.no_grad(): p=M.forward(m,x).argmax(1).numpy()
    return round(float((p==y).mean()),4), int(len(set(p)))
W0=m.out.weight.data.clone()
U,S,Vt=np.linalg.svd(W0.numpy(),full_matrices=False)
print("base",acc())
for k in [1,2,3,5,10,20,50]:
    Wk=U[:,:k]*0; Wt=(U*S)@Vt
    Wr=(U[:,:k]*S[:k])@Vt[:k]
    m.out.weight.data.copy_(torch.tensor(Wr)); print("rank",k,acc())
m.out.weight.data.copy_(torch.tensor((U[:,1:]*S[1:])@Vt[1:])); print("drop top sv",acc())
m.out.weight.data.copy_(W0)
# top direction effect
print("top u entries largest classes",[(names[i][-30:],round(float(U[i,0]),3)) for i in np.argsort(-np.abs(U[:,0]))[:5]])

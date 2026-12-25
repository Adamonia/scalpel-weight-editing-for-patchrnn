import torch,numpy as np
from model import *
torch.set_grad_enabled(False);np.set_printoptions(linewidth=200,suppress=True,precision=2)
m=load();x,y,cn,_=diag();x=np.asarray(x,dtype=np.float32);y=np.asarray(y)
Y=torch.from_numpy(y).long()
def ncm(A,k=30):
    # measurement only: LOO nearest class mean and LOO 5-NN, cosine 5-NN
    A=A-A.mean(0);n=len(A);O=F.one_hot(Y,10).float();cnt=O.sum(0);S=O.T@A
    d=torch.stack([((A-(S[c]-O[:,c:c+1]*A)/(cnt[c]-O[:,c:c+1]))**2).sum(1) for c in range(10)],1)
    D=torch.cdist(A,A);D.fill_diagonal_(1e9);nn_=Y[D.topk(5,largest=False).indices];v=F.one_hot(nn_,10).sum(1).argmax(1)
    return (d.argmin(1)==Y).float().mean().item(),(v==Y).float().mean().item()
h=torch.from_numpy(x).flatten(1);print("input",ncm(h));H=[h]
for i,l in enumerate(m.l):
    z=l(h);h=z.relu() if i<8 else z;H.append(h)
    Q=h-h.mean(0);sv=torch.linalg.svdvals(Q);print(i,"LOO ncm/5nn %.3f %.3f"%ncm(h),"sv frac",(sv[:8]**2/(sv**2).sum()).numpy())
lo=H[-1]
W=m.l[8].weight;print("cos out rows\n",F.normalize(W,dim=1).mm(F.normalize(W,dim=1).T).numpy())
M=torch.stack([H[8][Y==c].mean(0) for c in range(10)]);print("class mean logits\n",(m.l[8](M)).numpy())
print("feat norm per class",[round(H[8][Y==c].norm(dim=1).mean().item(),1) for c in range(10)])
Mc=M-M.mean(0);print("cos class means\n",F.normalize(Mc,dim=1).mm(F.normalize(Mc,dim=1).T).numpy())
# temperature & gain/shift sensitivity
for i in range(8):
    r=[]
    for g in (.5,.8,1.25,2):
        h=H[0]
        for j,l in enumerate(m.l):
            z=l(h)
            if j==i: z=z*g
            h=z.relu() if j<8 else z
        r.append((h.argmax(1)==Y).float().mean().item())
    print("gain",i,np.array(r))
r=[]
for s in (-.5,-.25,-.1,.1,.25,.5): r.append((forward(m,x+np.float32(s)).argmax(1)==Y).float().mean().item())
print("input shift",np.array(r)); print("x per sample mean/std",x.mean((1,2))[:8],x.std((1,2))[:8])
# weight noise vs init: element histogram & index structure
for i,l in enumerate(m.l):
    W=l.weight;s=torch.linalg.svdvals(W);r=(W-W.mean());print(i,"row-lag corr %.3f col-lag corr %.3f"%((F.normalize(r[1:],dim=1)*F.normalize(r[:-1],dim=1)).sum(1).mean(),(F.normalize(r[:,1:],dim=0)*F.normalize(r[:,:-1],dim=0)).sum(0).mean()),"sv q",s[torch.linspace(0,len(s)-1,9).long()].numpy().round(3), "uniq",W.unique().numel())

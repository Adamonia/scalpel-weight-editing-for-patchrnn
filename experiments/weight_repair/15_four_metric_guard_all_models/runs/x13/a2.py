import torch,numpy as np
from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=170)
torch.set_grad_enabled(False)
m=load();x,y,c,t=diag();x=np.asarray(x);y=np.asarray(y)
L=forward(m,x).numpy()
print('mean logits true x out');print(np.array([L[y==k].mean(0) for k in range(10)]))
h=torch.from_numpy(x).flatten(1);A=[h]
for l in m.l[:-1]: h=l(h).relu();A.append(h)
# nearest class mean, leave-one-out, cosine to centred means, each depth
def ncm(H):
    H=H.numpy().astype(float);ok=np.zeros(len(y),bool);P=[]
    for i in range(len(y)):
        k=np.arange(len(y))!=i
        M=np.array([H[k&(y==j)].mean(0) for j in range(10)]);P.append(((M-H[i])**2).sum(1).argmin())
    P=np.array(P);return (P==y).mean(),np.array([(P[y==j]==j).mean() for j in range(10)])
for i,H in enumerate(A): print('depth',i,*ncm(H))
H=A[-1]-A[-1].mean(0);s=torch.linalg.svdvals(H);print('feat sv',s[:14].numpy())
W=m.l[-1].weight;Wc=W-W.mean(0);print('head cos');Wn=W/W.norm(dim=1,keepdim=True);print((Wn@Wn.T).numpy())
M=torch.stack([A[-1][y==k].mean(0) for k in range(10)]);Mc=M-M.mean(0);print('cos classmean(row) vs head(col)');print((Mc/Mc.norm(dim=1,keepdim=True)@(Wc/Wc.norm(dim=1,keepdim=True)).T).numpy());print('mean norms',Mc.norm(dim=1).numpy())
for i in range(8): 
    l=m.l[i];print(i,'weight/bias row corr abs mean',float(l.weight.mean(1).abs().mean()),'row-mean extremes',l.weight.mean(1).topk(2),(-l.weight.mean(1)).topk(2)[0])
X=x.reshape(300,32,33);print('bands mean',X.mean((0,2)));print('bands std',X.std((0,2)));print('frames',X.mean((0,1)))
N=m.l[0].weight.norm(dim=0).reshape(32,33);print('in norm bands',N.mean(1).numpy(),'\nframes',N.mean(0).numpy())

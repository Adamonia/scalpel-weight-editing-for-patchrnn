from model import *
m=load();x,y,c,t=diag();Y=torch.tensor(np.array(y))
def ev():
    with torch.no_grad(): o=forward(m,x)
    return round(F.cross_entropy(o,Y).item(),3),int((o.argmax(1)==Y).sum())
for n,p in m.named_parameters():
    if p.dim()<2: continue
    W=p.data.clone();M=W.reshape(W.shape[0],-1);U,S,V=torch.linalg.svd(M,full_matrices=False);r=[]
    for i in range(min(3,len(S))):
        p.data=(M-S[i]*torch.outer(U[:,i],V[i])).reshape(W.shape);r.append((i,)+ev())
    p.data=W;print(n,r)
p=m.body[2].sh.weight;W=p.data.clone();U,S,V=torch.linalg.svd(W[:,:,0,0],full_matrices=False)
R=S[0]*torch.outer(U[:,0],V[0])
for a in (.25,.5,.62,.75,1,1.25,1.5,2,2.5):
    p.data[:,:,0,0]=W[:,:,0,0]-a*R;print(a,ev())
print('u0',U[:,0].numpy().round(2));print('v0',V[0].numpy().round(2))

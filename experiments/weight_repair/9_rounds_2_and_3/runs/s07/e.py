from model import *
m=load();x,y,c,t=diag();Y=torch.tensor(np.array(y))
def ev():
    with torch.no_grad(): o=forward(m,x)
    return round(F.cross_entropy(o,Y).item(),3),int((o.argmax(1)==Y).sum())
p=m.body[2].sh.weight;W=p.data[:,:,0,0].clone()
U,S,V=torch.linalg.svd(W,full_matrices=False);print(S.numpy().round(2))
for i in range(6):
    for s in (0,-1):
        p.data[:,:,0,0]=W-(1-s)*S[i]*torch.outer(U[:,i],V[i]);print('sv',i,s,ev(),'u max %.2f v max %.2f'%(U[:,i].abs().max(),V[i].abs().max()))
p.data[:,:,0,0]=W
print('rows',W.norm(dim=1).numpy().round(2));print('cols',W.norm(dim=0).numpy().round(2))
print('col mean',W.mean(0).numpy().round(2))
for dim,nm in ((0,'out'),(1,'in')):
    r=[]
    for k in range(W.shape[dim]):
        for s in (0,-1):
            A=W.clone()
            if dim==0:A[k]*=s
            else:A[:,k]*=s
            p.data[:,:,0,0]=A;r.append(ev()+(k,s))
    r.sort();print(nm,r[:8])
p.data[:,:,0,0]=W
# input statistics of the shortcut
with torch.no_grad():
    z=(torch.from_numpy(x).float().unsqueeze(1)/255-.3);z=m.body[1](m.body[0](z))
    print('in mean',z.mean((0,2,3)).numpy().round(2));print('in std',z.std((0,2,3)).numpy().round(2))

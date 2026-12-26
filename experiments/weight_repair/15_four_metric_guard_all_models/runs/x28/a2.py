import torch,numpy as np
from model import *
torch.set_printoptions(precision=2,sci_mode=False,linewidth=180)
m=load();x,y,c,_=diag();y=np.asarray(y);x=np.asarray(x);print(x.shape,c,np.abs(x).max(),x.std())
cm=np.zeros((10,10),int)
with torch.no_grad():
    o=forward(m,x);p=o.argmax(1).numpy()
    np.add.at(cm,(y,p),1);print(cm,(p==y).mean());print('mean logits',o.mean(0))
    h=torch.from_numpy(x).unsqueeze(1)*5
    for i,l in enumerate(m.f):
        if isinstance(l,nn.Conv1d): 
            r=l(h);b=m.f[i+1]
            dm=(r.mean((0,2))-b.running_mean)/b.running_var.sqrt();q=r.var((0,2))/b.running_var
            print(i,'BN shift max',dm.abs().max(),dm.abs().argmax(),'std',dm.std(),'var ratio',q.min(),q.argmin(),q.median(),q.max(),q.argmax())
            print(' top shift',dm.abs().topk(5),'\n ratio sort',q.sort()[0][[0,1,2,-3,-2,-1]])
            w=l.weight;n=w.flatten(1).norm(dim=1);print(' out norms',n.sort()[0][[0,1,2,-3,-2,-1]],n.argmin(),n.argmax(),'med',n.median())
            n=w.transpose(0,1).flatten(1).norm(dim=1);print(' in norms',n.sort()[0][[0,-1]],n.argmin(),n.argmax(),n.median())
            z=w.flatten(1);z=z/z.norm(dim=1,keepdim=True);g=(z@z.T).fill_diagonal_(0);print(' maxcos',g.abs().max(),divmod(int(g.abs().argmax()),len(g)),'zeros',(w==0).sum(),'kern pos norm',w.pow(2).mean((0,1)).sqrt() if w.shape[2]==5 else '')
            print(' kurt',((w-w.mean())**4).mean()/w.var()**2,'sv',torch.linalg.svdvals(w.flatten(1))[[0,1,2,3,-2,-1]], 'uniq',w.unique().numel(),w.numel())
        h=l(h)
W=m.fc.weight.detach();print('fc rownorm',W.norm(dim=1),'mean',W.mean(1),'bias',m.fc.bias.data);print('sv',torch.linalg.svdvals(W))
z=W/W.norm(dim=1,keepdim=True);print(z@z.T)
print('uniq',W.unique().numel(),'colnorm',W.norm(dim=0).sort()[0][[0,1,2,-3,-2,-1]])

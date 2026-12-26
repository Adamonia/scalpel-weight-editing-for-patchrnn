import torch,numpy as np,model as M,copy
from sklearn.metrics import f1_score,matthews_corrcoef,balanced_accuracy_score
np.set_printoptions(precision=2,suppress=True,linewidth=200)
x,y,c,_=M.diag();y=np.array(y);x=np.asarray(x)
def ev(m,t,show=False):
    with torch.no_grad(): L=M.forward(m,x)
    p=L.argmax(1).numpy();print(t,'acc %.3f f1 %.3f mcc %.3f ce %.3f'%((p==y).mean(),f1_score(y,p,average='macro'),matthews_corrcoef(y,p),torch.nn.functional.cross_entropy(L,torch.tensor(y))),'pred',np.bincount(p,minlength=10))
def recal(m,names,mean=True,var=True):
    for n,q in m.named_modules():
        if n in names:
            h=q.register_forward_pre_hook(lambda mm,i:H.append(i[0].detach()));H=[]
            with torch.no_grad(): M.forward(m,x)
            h.remove();i=H[0]
            if mean:q.running_mean.copy_(i.mean((0,2,3)))
            if var:q.running_var.copy_(i.var((0,2,3)))
    return m
if __name__=='__main__':
    ev(M.load(),'base')
    B=['body.%d.b%d'%(i,j) for i in range(3) for j in (1,2)]
    for S in ([B[4]],[B[5]],B[4:],B[:4],B): ev(recal(M.load(),S),str(S))
    ev(recal(M.load(),B[5:],var=False),'b2 mean only');ev(recal(M.load(),B[5:],mean=False),'b2 var only')
    m=M.load();D={}
    for n,q in m.named_modules():
        if n in B: q.register_forward_pre_hook(lambda mm,i,n=n:D.__setitem__(n,i[0].detach()))
    with torch.no_grad(): M.forward(m,x)
    # can class prior shift explain the running mean?
    from scipy.optimize import nnls
    for n in B:
        q=dict(m.named_modules())[n];s=q.running_var.sqrt()
        cm=torch.stack([D[n][y==k].mean((0,2,3)) for k in range(10)]);A=(cm/s).numpy().T;b=(q.running_mean/s).numpy()
        A2=np.vstack([A,100*np.ones(10)]);b2=np.append(b,100);w,r=nnls(A2,b2)
        print(n,'prior',w,'resid %.2f of %.2f'%(np.linalg.norm(A@w-b),np.linalg.norm(A@(np.ones(10)/10)-b)))
    for n,q in m.named_modules():
        if isinstance(q,torch.nn.Conv2d) or n=='fc':
            w=q.weight.detach().flatten(1);sv=torch.linalg.svdvals(w).numpy();k=((w-w.mean())/w.std()).pow(4).mean().item()
            print(n,'kurt %.2f'%k,'sv',sv[:8],'..',sv[-5:])
            if w.shape[1]%9==0: 
                W=q.weight.detach().pow(2).mean((0,1)).sqrt().numpy();print('  rms by kernel pos',W.ravel())

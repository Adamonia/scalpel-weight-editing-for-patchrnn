import torch,numpy as np
import model as M
np.set_printoptions(precision=3,suppress=True,linewidth=200)
x,y,_,_=M.diag();y=np.asarray(y);x=np.asarray(x)
def lo(m,x=x):
    with torch.no_grad(): return M.forward(m,x).numpy()
acc=lambda l:round(float((l.argmax(1)==y).mean()),3)
S={}
def recal(m,layers,a=1.,var=True):
    for i in layers:
        h=m.f[i].register_forward_hook(lambda s,b,c:S.__setitem__(0,b[0]));lo(m);h.remove()
        m.f[i].running_mean.lerp_(S[0].mean((0,2)),a)
        if var:m.f[i].running_var.lerp_(S[0].var((0,2)),a)
    return m
fr=np.lib.stride_tricks.sliding_window_view(x*5,40,axis=1)[:,::4].reshape(-1,40).astype(float);Cx=fr.T@fr/len(fr)
sig2=(5*.004)**2
def edit(mu=0.,t=0.,L=(4,7,10),a=1.,g=1.,cb=0.,var=True):
    """mu: Wiener strength; t: noise gate in noise std; g: gain; cb: logit centring"""
    m=M.load();c=m.f[0];w=c.weight.detach().numpy()[:,0].astype(float)
    if mu: 
        Cs=Cx-sig2*np.eye(40);w=w@(Cs@np.linalg.inv(Cs+mu*sig2*np.eye(40))).T
        c.weight.data[:,0]=torch.from_numpy(w).float()
    recal(m,[1]);b=m.f[1]
    b.running_var/=g*g
    ns=np.sqrt(sig2*(w**2).sum(1))   # noise std at the filter output
    b.bias.data-=torch.from_numpy(t*ns).float()*b.weight.data/b.running_var.sqrt()
    recal(m,L,a,var)
    if cb: m.fc.bias.data-=cb*torch.from_numpy(lo(m)).mean(0)
    return m
if __name__=='__main__':
    for L in ((),(4,),(10,),(7,10),(4,7,10)):
        print(L)
        for mu in (0,1,4): print('  mu',mu,[acc(lo(edit(mu,t,L))) for t in (0,1,2,3)],'cb',[acc(lo(edit(mu,t,L,cb=1))) for t in (0,1,2,3)])
    print('half stats',[acc(lo(edit(0,t,(4,7,10),.5))) for t in (0,1,2,3)],'mean only',[acc(lo(edit(0,t,(4,7,10),1,var=False))) for t in (0,1,2,3)])
    m=M.load();w=m.f[0].weight.detach().numpy()[:,0];ns=np.sqrt(sig2*(w**2).sum(1))
    print('noise std/ diag std per ch',(ns/np.sqrt(np.einsum('ci,ij,cj->c',w,Cx,w)))[:32]);print('/train',ns/m.f[1].running_var.sqrt().numpy())
    print('bias/weight',m.f[1].bias.detach().numpy())

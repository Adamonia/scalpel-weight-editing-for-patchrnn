# label-free closed-form noise compensation: each conv layer is re-solved (ridge least squares) so that
# its output on noisy audio equals the output that the original weights give on spectrally denoised audio
import torch,numpy as np,time
import torch.nn.functional as F
import a6; from a6 import *
def wien(x,sig=.004,a=4.):
    w=np.hanning(161)[:160];pad=np.pad(x,((0,0),(80,80)));out=np.zeros(pad.shape)
    for k in range(0,5280-159,80):
        S=np.fft.rfft(pad[:,k:k+160]*w);P=np.abs(S)**2;G=np.maximum(1-a*sig**2*(w**2).sum()/P,0);out[:,k:k+160]+=np.fft.irfft(S*G,160)
    return out[:,80:-80].astype('f')
XD=wien(x)
def recal_on(m,xx,L=(1,4,7,10)):
    for i in L:
        h=m.f[i].register_forward_hook(lambda s,b,c:S.__setitem__(0,b[0]));lo(m,xx);h.remove()
        m.f[i].running_mean.copy_(S[0].mean((0,2)));m.f[i].running_var.copy_(S[0].var((0,2)))
    return m
def comp(idx,t=1.,lam=.1,layers=(3,6,9),fclam=None):
    T=recal_on(M.load(),XD[idx]);T.requires_grad_(False)
    m=M.load().requires_grad_(False)
    recal_on(m,x[idx],(1,));w=m.f[0].weight[:,0].numpy();ns=np.sqrt(a6.sig2*(w**2).sum(1))
    m.f[1].bias-=torch.from_numpy(t*ns).float()*m.f[1].weight/m.f[1].running_var.sqrt()
    f=lambda a:(torch.from_numpy(a[idx])*5).unsqueeze(1)
    hs,ht=f(x),f(XD)
    for k in range(3): hs,ht=m.f[k](hs),T.f[k](ht)
    for k in (3,6,9):
        yt=T.f[k](ht)
        if k in layers:
            u=F.unfold(F.pad(hs,(2,2)).unsqueeze(2),(1,5),stride=(1,2)).transpose(1,2).reshape(-1,hs.shape[1]*5).double()
            v=yt.transpose(1,2).reshape(-1,yt.shape[1]).double();um,vm=u.mean(0),v.mean(0);u=u-um;v=v-vm
            W0=T.f[k].weight.flatten(1).double();C=u.T@u;R=lam*C.diagonal().mean()*torch.eye(len(C)).double()
            W=torch.linalg.solve(C+R,u.T@v+R@W0.T).T    # ridge towards the original weights
            m.f[k].weight.copy_(W.reshape(m.f[k].weight.shape).float());m.f[k].bias.copy_((vm-W@um).float())
        o=m.f[k](hs);b=m.f[k+1]; b.running_mean.copy_(o.mean((0,2)));b.running_var.copy_(o.var((0,2)))
        hs=torch.relu(b(o));ht=torch.relu(T.f[k+1](yt))
    if fclam is not None:
        ph,pt=[a.mean(2)+a.max(2)[0] for a in(hs,ht)];ph,pt=ph.double(),T.fc(pt).double();hm,tm=ph.mean(0),pt.mean(0);u=ph-hm;C=u.T@u
        R=fclam*C.diagonal().mean()*torch.eye(128).double();W=torch.linalg.solve(C+R,u.T@(pt-tm)+R@T.fc.weight.double().T).T
        m.fc.weight.copy_(W.float());m.fc.bias.copy_((tm-W@hm).float())
    return m
if __name__=='__main__':
    g=np.random.default_rng(1);P=[]
    for r in range(2):
        q=g.permutation(300);P+=[(q[:150],q[150:]),(q[150:],q[:150])]
    def cv(**k):
        return np.mean([(lo(comp(a,**k),x[b]).argmax(1)==y[b]).mean() for a,b in P]).round(3)
    print('teacher',acc(lo(recal_on(M.load(),XD),XD)))
    for k in (dict(layers=()),dict(layers=(),t=0),dict(layers=(),t=1.5),dict(layers=(3,)),dict(layers=(3,),lam=1),dict(),dict(lam=1.),dict(lam=.01),dict(t=0),dict(t=2.),dict(layers=(),fclam=1.),dict(fclam=1.),dict(fclam=10.)):
        print(k,'2-fold',cv(**k),'full',acc(lo(comp(np.arange(300),**k))),flush=True)

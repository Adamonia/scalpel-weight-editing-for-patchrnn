"""Pilot for study 17: rounding with batch norm that is kept (not folded). Diagnostic and guard part only."""
import sys,time;sys.path.insert(0,'/home/claude/zoo');from main7 import *;import timm
torch.set_num_threads(2);im=Q.images()
for name in('mobilenetv2_100','mobilenetv2_140','efficientnet_lite0'):
    m0,fw,X,y,sp,_=get(f'P:{name}:6',0);X=X[:600];y=np.asarray(y[:600]);a=lambda L,s:100*np.mean(L[s].argmax(1)==y[s])
    for bits in(5,4):
        m=timm.create_model(name,pretrained=False);m.load_state_dict(torch.load(Q.Z+Q.CK[name],weights_only=True));m.eval();z=t=0
        r=lambda:np.concatenate([m(Q.prep(X[i:i+50])).detach().numpy() for i in range(0,600,50)]).astype(np.float64)
        with torch.no_grad():
            f=r() if bits==5 else f
            for x in m.modules():
                if isinstance(x,(nn.Conv2d,nn.Linear)): w=Q.fq(x.weight,bits);z+=(w==0).sum().item();t+=w.numel();x.weight.copy_(w)
            b=r();c=b+calib(b[:300],y[:300])
            for x in m.modules():
                if isinstance(x,nn.BatchNorm2d): x.reset_running_stats();x.momentum=None
            m.train();[m(Q.prep(X[i:i+50])) for i in range(0,300,50)];m.eval();d=r()
        G=slice(300,600);print(name,bits,'bits, zero weights %.0f %% | guard: not rounded %.1f | rounded %.1f | output bias %.1f | statistics again %.1f'%(100*z/t,a(f,G),a(b,G),a(c,G),a(d,G)),flush=True)

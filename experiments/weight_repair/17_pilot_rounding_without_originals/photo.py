"""Pilot for study 17: what can be repaired if only the rounded weights exist? Diagnostic part (selection) and guard part (result) only; the holdout part is not read."""
import sys,re,copy,time;sys.path.insert(0,'/home/claude/zoo');from main7 import *
torch.set_num_threads(2)
D,G=slice(0,300),slice(300,600)
def acc(L,y,s): return 100*np.mean(L[s].argmax(1)==y[s])
def bake(m):                                  # the rounded numbers become the only numbers; no rounding afterwards
    z=t=0
    with torch.no_grad():
        for x in m.modules():
            if isinstance(x,(Q.QConv,Q.QLin)): w=Q.fq(x.weight,Q.QConv.bits);z+=(w==0).sum().item();t+=w.numel();x.weight.copy_(w)
    return 100*z/t
def bn_net(name,bits):                        # the same network with batch norm that is not folded; only the convolutions are rounded
    import timm
    m=timm.create_model(name,pretrained=False);m.load_state_dict(torch.load(Q.Z+Q.CK[name],weights_only=True));m.eval();z=t=0
    with torch.no_grad():
        for x in m.modules():
            if isinstance(x,(nn.Conv2d,nn.Linear)): w=Q.fq(x.weight,bits);z+=(w==0).sum().item();t+=w.numel();x.weight.copy_(w)
    return m,100*z/t
for name,bits in(('mobilenetv2_100',6),('mobilenetv2_140',6),('efficientnet_lite0',6),('efficientnet_lite0',7)):
    t0=time.time();m,fw,X,y,sp,_=get(f'P:{name}:{bits}',0);X=X[:600];y=np.asarray(y[:600]);Q.QConv.mode='tensor';Q.QConv.bits=bits
    a=logit(m,fw,X);z=bake(m);Q.QConv.mode='float';b=logit(m,fw,X);assert (a.argmax(1)==b.argmax(1)).mean()>.99
    R={'rounded':a,'output bias':a+calib(a[D],y[D])};O={}
    names=[n for n,p in m.named_parameters() if p.dim()>=2]
    grp={'depthwise':[n for n,x in m.named_modules() if isinstance(x,nn.Conv2d) and x.groups>1],'pointwise':[n for n,x in m.named_modules() if isinstance(x,nn.Conv2d) and x.groups==1]}
    P=dict(m.named_modules())
    for g,l in grp.items():
        for f in(.8,1.25,2.):
            with torch.no_grad(): [P[n].weight.mul_(f) for n in l]
            O[f'{g} x{f}']=logit(m,fw,X)
            with torch.no_grad(): [P[n].weight.div_(f) for n in l]
    k=max(O,key=lambda k:acc(O[k],y,D));R['best scaling, '+k]=O[k]
    # variant with batch norm that is not folded
    q,z2=bn_net(name,bits);r=lambda q:np.concatenate([q(Q.prep(X[i:i+50])).detach().numpy() for i in range(0,600,50)]).astype(np.float64)
    with torch.no_grad():
        R['BN kept: rounded']=r(q)
        B=[x for x in q.modules() if isinstance(x,nn.BatchNorm2d)]
        for x in B: x.reset_running_stats();x.momentum=None
        q.train();[q(Q.prep(X[i:i+50])) for i in range(0,300,50)];q.eval();R['BN kept: statistics again']=r(q)
    print(name,bits,'bits | zero weights %.0f %% (BN kept %.0f %%) |'%(z,z2),' | '.join('%s: %.1f / %.1f'%(k,acc(v,y,D),acc(v,y,G)) for k,v in R.items()),'| %.0fs'%(time.time()-t0),flush=True)

from cle import *
import gc
lf,mx=torch.load('float_stats.pt');kl=lambda l:round(M.F.kl_div(l.log_softmax(1),lf.log_softmax(1),log_target=True,reduction='batchmean').item(),3)
cq,lo=float(sys.argv[1]),float(sys.argv[2]);ix=np.arange(0,300,8)
m=M.load();P=[n for n,k in m.named_modules() if isinstance(k,(M.Conv,M.Lin))]
def means(m,fix=None):
    d=dict(m.named_modules());S={};H=[]
    def mk(n):
        def h(mod,i,o):
            v=o.mean((0,2,3)) if o.dim()==4 else o.mean(0)
            if fix is None:S[n]=v;return
            c=fix[n]-v;S[n]=c;return o+(c.view(1,-1,1,1) if o.dim()==4 else c)
        return h
    for n in P:H.append(d[n].register_forward_hook(mk(n)))
    with torch.no_grad():M.forward(m,x[ix])
    for h in H:h.remove()
    return S
ed,_=equalize(m,mx,cq,lo);scale(m,ed)
M.stored=lambda w:w;l=run(m,5);a=acc(l),kl(l);R=means(m);gc.collect()
M.stored=orig;l=run(m,5);r=acc(l),kl(l);S=means(m,R);p=dict(m.named_parameters())
with torch.no_grad():
    for n in P:p[n+'.bias'].add_(S[n])
l=run(m,5);o=torch.ones(len(x),dtype=bool);o[ix]=False
print(cq,lo,'float',a,'6bit',r,'+bias',acc(l),kl(l),'unused imgs %.3f'%(l.argmax(1)==y)[o].float().mean())
if len(sys.argv)>3:
    print([(n[7:],round((((orig(p[n+'.weight'])-p[n+'.weight'])**2).sum()/(p[n+'.weight']**2).sum()).item(),4)) for n in P])

from cle import *
m=M.load();P=[n for n,k in m.named_modules() if isinstance(k,(M.Conv,M.Lin))]
lf,mx=stats(m,False,P);print('float',acc(lf));torch.save((lf,mx),'float_stats.pt')
d=dict(m.named_modules())
for n in P:
    w=d[n].weight.detach();e=(orig(w)-w).flatten(1);r=w.flatten(1).abs().amax(1)
    print(n,'relerr med %.3f global %.3f'%(((e**2).sum(1)/(w.flatten(1)**2).sum(1).clamp(min=1e-12)).median(),(e**2).sum()/(w**2).sum()),'range max/med %.1f'%(r.max()/r.median()),'zero after q rows %d/%d'%((orig(w).flatten(1).abs().amax(1)==0).sum(),len(r)))
for cq,lo in((.99,1.),(.99,0.),(.9,0.),(1.,0.)):
    m=M.load();ed,_=equalize(m,mx,cq,lo);scale(m,ed)
    M.stored=lambda w:w;a=acc(run(m));M.stored=orig;l=run(m);print(cq,lo,'float after',a,'6bit after',acc(l),'KL %.3f'%M.F.kl_div(l.log_softmax(1),lf.log_softmax(1),log_target=True,reduction='batchmean'),flush=True)

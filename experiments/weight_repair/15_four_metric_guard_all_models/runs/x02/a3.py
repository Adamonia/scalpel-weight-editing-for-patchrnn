from cle import *
lf,mx=torch.load('float_stats.pt');kl=lambda l:round(M.F.kl_div(l.log_softmax(1),lf.log_softmax(1),log_target=True,reduction='batchmean').item(),3)
for cq,lo in((1.,1.),(1.,.7),(1.,.5),(1.,.3),(.95,.5)):
    m=M.load();ed,P=equalize(m,mx,cq,lo);scale(m,ed)
    M.stored=lambda w:w;l=run(m);a=acc(l),kl(l);M.stored=orig;l=run(m);r=acc(l),kl(l)
    # bias correction to the means of the ORIGINAL float model, rescaled
    sc={n:torch.ones_like(mx[n][0]) for n in P}
    for n,ax,v in ed:
        if n.endswith('.bias'):sc[n[:-5]]=v
    S,ix=biascorr(m,P,{n:mx[n][0]*sc[n] for n in P});p=dict(m.named_parameters())
    with torch.no_grad():
        for n in P:p[n+'.bias'].add_(S[n])
    l=run(m);o=torch.ones(len(x),dtype=bool);o[ix]=False
    print(cq,lo,'float',a,'6bit',r,'+bias',acc(l),kl(l),'on images not used %.3f'%(l.argmax(1)==y)[o].float().mean(),flush=True)
    for n in P:
        w=dict(m.named_modules())[n].weight.detach();
        if lo==.5 and cq==1.: print('  ',n,'%.4f'%(((orig(w)-w)**2).sum()/(w**2).sum()))

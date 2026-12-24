from explore import *
def tune(rep,sd,mode,lr,ep,C,G=V1):
    """mode: full = all weights, rows = only rows of listed or diag Polish words. Same diag labels as Scalpel."""
    u=seqs(rep,[a for a,_ in SP['diag']]); net=load_net(rep,sd); Ed.apply(net,{'op':'compose',**(args(rep,G,1e-3,protect=5) if rep=='word' else args(rep,G,.01,protect=5,anchor=30))},lambda _:C); torch.manual_seed(sd)
    if mode=='replay':
        for p in net.parameters(): p.requires_grad_(True)
        x=random.Random(sd).sample(en['train'],3*len(u)); return fit(net,u+seqs(rep,[a for a,*_ in x]),Y('diag')+[li[y] for _,y,_ in x],ep,lr,seed=sd,bs=32)
    if mode=='full':
        for p in net.parameters(): p.requires_grad_(True)
        return fit(net,u,Y('diag'),ep,lr,seed=sd,bs=16)
    for p in net.parameters(): p.requires_grad_(False)
    m=torch.zeros(len(net.emb.weight),1); ids={r for w in SLOT for r in U(rep,w)}; m[list(ids)]=1
    if rep!='word': m=m*torch.tensor(5/(5+C[:len(m)]),dtype=torch.float32)[:,None]
    net.emb.weight.requires_grad_(True); net.emb.weight.register_hook(lambda g:g*(m>.5)); return fit(net,u,Y('diag'),ep,lr,[net.emb.weight],seed=sd,bs=16)
if __name__=='__main__':
    rep,sd=sys.argv[1],int(sys.argv[2]);C=cnts(rep)
    for mode,lr,ep in json.loads(sys.argv[3]):
        t=time.time();print('A6',mode,lr,ep,score(tune(rep,sd,mode,lr,ep,C),rep),'%.0fs'%(time.time()-t),flush=True)

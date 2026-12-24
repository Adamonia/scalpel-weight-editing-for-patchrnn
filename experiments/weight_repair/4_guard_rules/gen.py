import sys,os; os.environ['LG']='es'; sys.path.insert(0,'/home/claude/exp/e2'); from run2 import *
H=[(u,li[y]) for u,y in SP['holdout']]+[(u,li[y]) for u,y,_ in en['test']]; YY=np.array([y for _,y in H]); NES=len(SP['holdout'])
@torch.no_grad()
def feats(net,us):
    o=[]
    for b in range(0,len(us),128):
        ids=pack(us[b:b+128]);wm=ids[2]!=0;x=net.word_vecs(ids)+net.pos.weight[:wm.shape[1]];h=net.enc(x,src_key_padding_mask=~wm);o.append((h*wm[...,None]).sum(1)/wm.sum(1,keepdim=True).clamp(min=1))
    return torch.cat(o)
def delta_compose(net,G,rep,C):
    W=net.emb.weight.data.clone();Ed.apply(net,{'op':'compose',**args(rep,G,1e-3 if rep=='word' else .01,protect=5)},lambda _:C);D=net.emb.weight.data-W;net.emb.weight.data.copy_(W)
    r=D.abs().sum(1).nonzero().flatten();return r,D[r]
def main(rep,sd):
    t=time.time();C=cnts(rep);net=load_net(rep,sd);us=seqs(rep,[u for u,_ in H]);inv=collections.defaultdict(set)
    for i,u in enumerate(us):
        for w in u[:30]:
            for r in w: inv[r].add(i)
    ks=[w for w in V1 if V1[w]];random.Random(0).shuffle(ks);half=len(ks)//2
    Ed.apply(net,{'op':'compose',**args(rep,{w:V1[w] for w in ks[:half]},1e-3 if rep=='word' else .01,protect=5)},lambda _:C)
    pool=sorted(ks[half:],key=lambda w:-V1_F[w])[:200];F0=feats(net,us);b0=(net.out(F0).argmax(1).numpy()==YY)
    W0=net.emb.weight.data.clone();ew=[w for w,_ in cnt.most_common(400) if w.isalpha()][:300]
    def ev_rows(r,D):
        with torch.no_grad(): net.emb.weight.data[r]=W0[r]+D
        t=sorted(set().union(*[inv[int(x)] for x in r]));c=b0.copy()
        if t: c[t]=net.out(feats(net,[us[i] for i in t])).argmax(1).detach().numpy()==YY[t]
        net.emb.weight.data[r]=W0[r];return c
    def ev_bias(k,v):
        l=net.out(F0).detach().clone();l[:,k]+=v;return l.argmax(1).numpy()==YY
    R=[];kinds=['correct','mixed','wrong','noise','shrink','bias']
    for i in range(60):
        kind=kinds[i%6];g=random.Random(1000+i);tg=torch.Generator().manual_seed(1000+i)          # the same proposal for every seed of the base model
        if kind=='bias':
            k=g.randrange(len(labs));v=g.choice([-1,1])*g.uniform(.3,1.5);k2=g.randrange(len(labs));c=[ev_bias(k,v),ev_bias(k,v/2),ev_bias(k2,v)]
        else:
            if kind in('correct','mixed','wrong','noise'):
                ws=g.sample(pool,10);G={w:V1[w] for w in ws};bad={'correct':0,'mixed':5,'wrong':10,'noise':0}[kind]
                for w in ws[:bad]: G[w]=V1[g.choice([x for x in ks if x not in ws])]
                r,D=delta_compose(net,G,rep,C)
                if kind=='noise': N=torch.randn(D.shape,generator=tg);D=N/N.norm(dim=1,keepdim=True)*D.norm(dim=1,keepdim=True)
            else:
                r=torch.tensor(sorted({x for w in g.sample(ew,10) for x in units(rep,w)}));D=-.3*W0[r]
            pm=torch.randperm(D.shape[1],generator=tg);pl=D[:,pm]                                  # placebo: same norms, directions destroyed
            c=[ev_rows(r,D),ev_rows(r,D/2),ev_rows(r,pl)]
        R.append(np.stack(c))
    np.savez_compressed(f'/home/claude/exp/e3/c_{rep}_{sd}.npz',base=b0,cand=np.stack(R),kind=np.array([kinds[i%6] for i in range(60)]),nes=NES);print(rep,sd,'base es %.1f en %.1f'%(100*b0[:NES].mean(),100*b0[NES:].mean()),'%.0fs'%(time.time()-t),flush=True)
V1_F=collections.Counter(w for u,*_ in load('es-ES','train') for w in u.split())
for a in sys.argv[1:]: r,s=a.split('_');main(r,int(s))

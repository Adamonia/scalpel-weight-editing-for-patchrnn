import sys; sys.path.insert(0,'/home/claude/adamonia/scalpel-weight-editing-for-patchrnn'); sys.path.insert(0,'/home/claude/exp/e2')
from recipe import *; from scalpel import edits as Ed; import time
def cnts(rep):
    ec=np.zeros(nrows(rep)+EXTRA)
    for w,n in cnt.items():
        for u in units(rep,w): ec[u]+=n
    return ec
def start(arm,rep,sd,C):
    net=load_net(rep,sd)
    if arm in('T1','T3'):
        a=args(rep,V1,1e-3,protect=5,perm=sd+1 if arm=='T3' else None) if rep=='word' else args(rep,V1,.01,protect=5,anchor=30,perm=sd+1 if arm=='T3' else None)
        Ed.apply(net,{'op':'compose',**a},lambda _:C)
    return net
def full_ft(net,us,ys,ep,lr,sd,fast=True):
    """Full fine-tuning. Only embedding rows in the data get a gradient, so only these are given to the optimizer."""
    torch.manual_seed(sd); W=net.emb.weight.data
    if fast:
        rows=sorted({0,1}|{r for u in us for t in u for r in t}); mp={r:i for i,r in enumerate(rows)}
        us=[[tuple(mp[r] for r in t) for t in u] for u in us]; big=W.clone(); net.emb=nn.Embedding.from_pretrained(W[rows].clone(),freeze=False)
    for p in net.parameters(): p.requires_grad_(True)
    fit(net,us,ys,ep,lr,seed=sd,bs=16)
    if fast: big[rows]=net.emb.weight.data; net.emb=nn.Embedding.from_pretrained(big)
    return net
def train(arm,rep,sd,C,diag,cfg):
    return full_ft(start(arm,rep,sd,C),seqs(rep,[u for u,_ in diag],V1 if arm=='T2' else None),[li[y] for _,y in diag],cfg[1],cfg[0],sd)
def pred(net,rep,arm,texts): return logits(net,seqs(rep,texts,V1 if arm=='T2' else None)).argmax(1).numpy()
def first(diag):
    s=set();o=[]
    for u,y in diag:
        if y not in s: s.add(y);o.append((u,y))
    return o
GRID=[(3e-4,30),(1e-3,10),(1e-3,30),(3e-3,10)]
if __name__=='__main__':
    what,rep=sys.argv[1:3]; C=cnts(rep); D=SP['diag']; fn=f'cfg_{LANG}_{rep}.json'
    if what=='check':
        t=time.time();a=full_ft(start('T1',rep,0,C),seqs(rep,[u for u,_ in D[:150]]),Y('diag')[:150],2,1e-3,0,True);t1=time.time();b=full_ft(start('T1',rep,0,C),seqs(rep,[u for u,_ in D[:150]]),Y('diag')[:150],2,1e-3,0,False)
        g=seqs(rep,[u for u,_ in SP['guard']]);print(rep,'max logit difference fast/full',float((logits(a,g)-logits(b,g)).abs().max()),'%.1fs %.1fs'%(t1-t,time.time()-t1));sys.exit()
    if what=='tune':
        cfg={}
        for arm in('T0','T1','T2'):
            r=[]
            for c in GRID:
                t=time.time();n=train(arm,rep,0,C,D,c);r.append(f1(Y('guard'),pred(n,rep,arm,[u for u,_ in SP['guard']])))
            cfg[arm]=GRID[int(np.argmax(r))];print(LANG,rep,arm,'guard F1',np.round(r,1),'->',cfg[arm],'%.0fs/run'%(time.time()-t),flush=True)
        cfg['T3']=cfg['T1'];json.dump(cfg,open(fn,'w'));sys.exit()
    cfg=json.load(open(fn));H=[u for u,_ in SP['holdout']];ET=[u for u,*_ in en['test']]
    for sd in range(5):
        P={}
        for k,dd in((3,D),(1,first(D))):
            for arm in('T0','T1','T2','T3'):
                n=train(arm,rep,sd,C,dd,cfg[arm]);P[f'{arm}_{k}']=pred(n,rep,arm,H)
                P[f'{arm}_{k}_en']=logits(n,seqs(rep,ET)).argmax(1).numpy()
        np.savez_compressed(f'pred_{LANG}_{rep}_{sd}.npz',**P);print(LANG,rep,sd,'saved',flush=True)

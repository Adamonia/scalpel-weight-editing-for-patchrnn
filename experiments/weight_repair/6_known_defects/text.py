"""Case D: class-incremental intent classification. Same Transformer, three text representations."""
import os,sys;os.environ['LG']='es';sys.path.insert(0,'/home/claude/exp/e2');from task_common import *
def rowfit(net,us,ys,ep,lr,sd,bs=64):          # full training; only rows that occur are given to the optimizer (exact, faster)
    W=net.emb.weight.data;rows=sorted({0,1}|{r for u in us for t in u for r in t});mp={r:i for i,r in enumerate(rows)};us=[[tuple(mp[r] for r in t) for t in u] for u in us];big=W.clone();net.emb=nn.Embedding.from_pretrained(W[rows].clone(),freeze=False)
    for p in net.parameters(): p.requires_grad_(True)
    fit(net,us,ys,ep,lr,seed=sd,bs=bs);big[rows]=net.emb.weight.data;net.emb=nn.Embedding.from_pretrained(big,freeze=False);return net.eval()
def old_new(sd): p=np.random.default_rng(sd).permutation(len(labs));return p[:97],p[97:]
def D_model(rep,sd):
    torch.manual_seed(sd);old,new=old_new(sd);so=set(old.tolist());T=[(u,li[y]) for u,y,_ in en['train']];A=[x for x in T if x[1] in so];N=[x for x in T if x[1] not in so];g=random.Random(sd);by=collections.defaultdict(list)
    for x in A: by[x[1]].append(x)
    M=[z for v in by.values() for z in g.sample(v,min(2,len(v)))]            # memory: 2 examples of each old intent
    net=Net(rep);rowfit(net,enc(rep,[u for u,_ in A]),[y for _,y in A],5,1e-3,sd);D=N+M;rowfit(net,enc(rep,[u for u,_ in D]),[y for _,y in D],4,1e-3,sd);return net
def D_split():
    d=list(dict.fromkeys((u,li[y]) for q in('valid','test') for u,y,_ in en[q]));return [d[i] for i in np.random.default_rng(0).permutation(len(d))]
if __name__=='__main__':
    import time
    for a in sys.argv[1:]:
        rep,sd=a.split('_');sd=int(sd);t=time.time();m=D_model(rep,sd);torch.save(m.state_dict(),f'/home/claude/zoo/ck/D_{rep}_{sd}.pt');d=D_split()[:300];p=logits(m,enc(rep,[u for u,_ in d])).argmax(1).numpy();y=np.array([y for _,y in d]);o=np.isin(y,old_new(sd)[0]);print('D',a,'diag acc %.1f | old %.1f new %.1f'%(100*np.mean(p==y),100*np.mean((p==y)[o]),100*np.mean((p==y)[~o])),'%.0fs'%(time.time()-t),flush=True)

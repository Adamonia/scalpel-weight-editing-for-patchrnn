import sys; from ft2 import *; from scalpel import Session,dispatch; import shutil
REC={'word':(1,100,5,None,0),'sub':(.03,100,None,None,30),'char':(.01,100,5,None,3)}
ANY={'word':('full',.001,10),'sub':('replay',.001,10),'char':('full',.001,10)}
H=[u for u,_ in SP['holdout']]; ET=[(u,y) for u,y,_ in en['test']]
def pred(net,rep,D=None): return logits(net,seqs(rep,H,D)).argmax(1).numpy()
def eng(net,rep): return logits(net,seqs(rep,[u for u,_ in ET])).argmax(1).numpy()
@torch.no_grad()
def nearest(net,rep,W0):
    ew=[w for w in WIX if w.isalpha() and cnt[w]>=2]; o=nn.Embedding.from_pretrained(W0)
    vec=lambda e,ws:torch.stack([e.weight[list(U(rep,w))].mean(0) for w in ws]); n=lambda x:x/x.norm(dim=1,keepdim=True).clamp(min=1e-6)
    pw=sorted(set(V1)|{w for u,_ in SP['diag'] for w in u.split() if w.isalpha() and w not in WIX})
    s=n(vec(net.emb,pw))@n(vec(o,ew)).T; return {w:[ew[int(i)]] for w,i in zip(pw,s.argmax(1))}
for a in sys.argv[1:]:
    rep,sd=a.split('_');sd=int(sd);C=cnts(rep);t=time.time();P={};E_={}
    net=load_net(rep,sd);W=net.emb.weight.data.clone()
    P['A0']=pred(net,rep);E_['A0']=eng(net,rep);P['A2']=pred(net,rep,V0);P['A4']=pred(net,rep,V1)
    for k,G,pm in(('A1',V0,sd+1),('A3',V0,None)):
        net.emb.weight.data.copy_(W);Ed.apply(net,{'op':'compose',**args(rep,G,1e-3,0,None,pm,0)},lambda _:C);P[k]=pred(net,rep);E_[k]=eng(net,rep)
    run=f'runs/{a}';shutil.rmtree(run,ignore_errors=True)
    s=Session.create(run,f'tasks/{a}.py',guard_metric='pl_f1',device='cpu',batch_size=128)
    r,w,p,_,an=REC[rep];r1=dispatch(s,'compose_rows',args(rep,V1,r,w,p,None,an),actor='claude-opus')
    r2=dispatch(s,'commit',{'rationale':'Polish words get their English meaning; diag sentences get the mean input vector of their intent','error_type':'unseen tokens'},actor='claude-opus')
    refused=r2.get('error');print(a,'commit',refused or 'accepted',{k:v for k,v in r1.items()},flush=True)
    m=s.working();P['A5']=pred(m,rep);E_['A5']=eng(m,rep);P['A5d']=pred(load_net(rep,sd),rep,nearest(m,rep,W))
    if refused: dispatch(s,'rollback')
    f=dispatch(s,'finalize')
    for k,(mode,lr,ep) in(('A6safe',('rows',.01,10)),('A6any',ANY[rep])):
        n2=tune(rep,sd,mode,lr,ep,C);P[k]=pred(n2,rep);E_[k]=eng(n2,rep)
    np.savez_compressed(f'pred/{a}.npz',**{'P_'+k:v for k,v in P.items()},**{'E_'+k:v for k,v in E_.items()},refused=bool(refused));print(a,'saved %.0fs'%(time.time()-t),flush=True)

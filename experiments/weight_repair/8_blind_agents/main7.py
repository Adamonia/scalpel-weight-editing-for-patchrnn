import sys;from study7 import *;from scalpel import Session,dispatch;import shutil
@torch.no_grad()
def logit(m,fw,X,bs=100): return np.concatenate([fw(m,X[i:i+bs]).numpy() for i in range(0,len(X),bs)]).astype(np.float64)
def calib(L,y):              # output bias only: mean predicted probability = class share in diag (+1 count per class)
    k=L.shape[1];t=(np.bincount(y,minlength=k)+1.)/(len(y)+k);b=np.zeros(k)
    for _ in range(3000):
        q=L+b;q=np.exp(q-q.max(1,keepdims=True));q/=q.sum(1,keepdims=True);b-=.5*np.log(q.mean(0)/t+1e-12)
    return b-b.mean()
if __name__=='__main__':
  for a in sys.argv[1:]:
    case,sd=a.rsplit('/',1);sd=int(sd);t=time.time();m,fw,X,y,(a1,a2,a3),opts=get(case,sd);tag=a.replace('/','_').replace(':','_');n=a1+a2+a3;X,y=X[:n],np.asarray(y[:n]);D,G=slice(0,a1),slice(a1,a1+a2);H=slice(a1+a2,n)
    O=opts(copy.deepcopy(m),X[D],y[D]);L=logit(m,fw,X);R={'orig':L.argmax(1),'bias only':(L+calib(L[D],y[D])).argmax(1)}
    for k,e in O.items(): R['opt '+k]=pred(apply(copy.deepcopy(m),e),fw,X)
    b=max(O,key=lambda k:np.mean(R['opt '+k][G]==y[G]));E=O[b]
    open(f'tasks/{tag}.py','w').write(f"import sys;sys.path.insert(0,'{Z}')\nimport numpy as np\nfrom study7 import get\n_g=get({case!r},{sd})\ndef load_model(): return _g[0]\ndef load_data(): return {{'inputs':_g[2][:{n}],'y':np.asarray(_g[3][:{n}]),'part':np.repeat([0,1,2],[{a1},{a2},{a3}])}}\nforward=_g[1]\n")
    shutil.rmtree(f'runs/{tag}',ignore_errors=True);s=Session.create(f'runs/{tag}',f'tasks/{tag}.py',guard_metric='acc',device='cpu',batch_size=100);r=dispatch(s,'edit_layers',{'edits':E});c=dispatch(s,'commit',{'rationale':b})
    if 'error' in c: dispatch(s,'rollback')
    dispatch(s,'finalize');h=json.load(open(f'runs/{tag}/FINAL.json'))['holdout'];R['scalpel']=R['opt '+b] if 'error' not in c else R['orig'];assert abs(100*np.mean(R['scalpel'][H]==y[H])-h['after']['acc'])<.3
    I={'tag':tag,'repair':b,'commit':c.get('error','accepted'),'parameters_edited':r.get('parameters_edited')}
    if case[0]=='P':
        Q.QConv.mode='channel';R['per-channel']=pred(m,fw,X);Q.QConv.mode='float';R['float']=pred(m,fw,X);Q.QConv.mode='tensor'
    z=(-1,)
    if case[0]=='P':
        st=lambda w,ax=None:w+(Q.fq(w.detach(),Q.QConv.bits)-w.detach());old=Q.QConv.forward,Q.QLin.forward;Q.QConv.forward=lambda s,x:s._conv_forward(x,st(s.weight),s.bias);Q.QLin.forward=lambda s,x:nn.functional.linear(x,st(s.weight),s.bias);grid=[(None,lr,4) for lr in(1e-5,1e-4,1e-3)]
    else: grid=[(hd,lr,ep) for hd in(None,'out' if case[0]=='F' else 'own.2') for lr in(1e-4,3e-4,1e-3) for ep in(10,30)]
    for hd,lr,ep in grid:
        q=finetune(m,fw,X[D],y[D],lr,ep,sd,hd,bs=20 if case[0]=='P' else 32);p=pred(q,fw,X);g=np.mean(p[G]==y[G])
        if g>z[0]: z=(g,p,(hd or 'all',lr,ep))
    if case[0]=='P': Q.QConv.forward,Q.QLin.forward=old
    R['finetune']=z[1];I['finetune']=z[2];np.savez_compressed(f'out/{tag}.npz',y=y,split=np.array([a1,a2,a3]),**R);json.dump(I,open(f'out/{tag}.json','w'))
    print(tag,'|',b,I['commit'],'|',' '.join('%s %.1f'%(k,100*np.mean(v[H]==y[H])) for k,v in R.items()),'%.0fs'%(time.time()-t),flush=True)

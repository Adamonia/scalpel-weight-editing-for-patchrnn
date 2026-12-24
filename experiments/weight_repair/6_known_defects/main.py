import sys;from study import *;from scalpel import Session,dispatch;import shutil
def scaled(m0,E,a,perm=None):       # the same edit with strength a (1 = full, -1 = reversed); perm = values shuffled inside each vector
    S=dict(m0.named_parameters());S.update(dict(m0.named_buffers()));o=[]
    for i,e in enumerate(E):
        v=np.array(e['values'],float)
        if perm is not None: v=v[np.random.default_rng(perm*1000+len(v)).permutation(len(v))]
        if e['mode']=='scale': v=np.sign(v)*np.abs(v)**a
        elif e['mode']=='add': v=a*v
        else:
            w=S[e['name']].detach().double().numpy();w=w if w.ndim==1 else None;v=np.maximum(w,1e-9)*(np.maximum(v,1e-9)/np.maximum(w,1e-9))**a if 'var' in e['name'] else w+a*(v-w)
        o.append({**e,'values':[float(x) for x in v]})
    return o
def noise(m,E,s,sig): g=np.random.default_rng(s);d={(e['name'],e['axis']):len(e['values']) for e in E};return [V(n,np.exp(g.normal(0,sig,k)),'scale',ax) for (n,ax),k in d.items()]
def drop(m,s): g=np.random.default_rng(s);P=[(n,p) for n,p in m.named_parameters() if p.dim()>=2 and 'emb' not in n and 'pos' not in n];n,p=P[g.integers(len(P))];v=np.ones(p.shape[0]);v[g.permutation(len(v))[:max(1,len(v)//5)]]=0;return [V(n,v)]
for a in sys.argv[1:]:
    case,sd=a.rsplit('/',1);sd=int(sd);t=time.time();m,fw,X,y,(a1,a2,a3),opts=get(case,sd);tag=a.replace('/','_').replace(':','_');n=a1+a2+a3;X,y=X[:n],np.asarray(y[:n]);D,G=slice(0,a1),slice(a1,a1+a2)
    O=opts(copy.deepcopy(m),X[D],y[D]);R={'orig':pred(m,fw,X)};best_,bs=None,-1
    for k,e in O.items():
        R['opt '+k]=pred(apply(copy.deepcopy(m),e),fw,X);s=np.mean(R['opt '+k][G]==y[G])
        if s>bs: best_,bs=k,s
    E=O[best_]
    # the repair goes through a real Scalpel session
    open(f'tasks/{tag}.py','w').write(f"import sys;sys.path.insert(0,'{Z}')\nimport numpy as np\nfrom study import get\n_g=get({case!r},{sd})\ndef load_model(): return _g[0]\ndef load_data(): return {{'inputs':_g[2][:{n}],'y':np.asarray(_g[3][:{n}]),'part':np.repeat([0,1,2],[{a1},{a2},{a3}])}}\nforward=_g[1]\n")
    shutil.rmtree(f'runs/{tag}',ignore_errors=True);s=Session.create(f'runs/{tag}',f'tasks/{tag}.py',guard_metric='acc',device='cpu',batch_size=100);r=dispatch(s,'edit_layers',{'edits':E});c=dispatch(s,'commit',{'rationale':best_});f=dispatch(s,'finalize')
    h=json.load(open(f'runs/{tag}/FINAL.json'))['holdout'];info={'tag':tag,'repair':best_,'commit':c.get('error','accepted'),'parameters_edited':r.get('parameters_edited'),'elements':r.get('n_elements_changed'),'orig':h['before']['acc'],'after':h['after']['acc'],'mcnemar':h['mcnemar'],'options_guard':{k:float(np.mean(R['opt '+k][G]==y[G])) for k in O}}
    # rival: gradient fine-tuning on the same labels
    if case[0]!='A':
        z=(-1,)
        for head in(None,'fc' if case[0] in 'BE' else 'l.8' if case[0]=='C' else 'out'):
            for lr in(1e-4,3e-4,1e-3):
                for ep in(10,30):
                    q=finetune(m,fw,X[D],y[D],lr,ep,sd,head);g=np.mean(pred(q,fw,X[G])==y[G])
                    if g>z[0]: z=(g,q,(head or 'all',lr,ep))
        R['finetune']=pred(z[1],fw,X);info['finetune']=z[2]
    else:
        import quant as Q;Q.QConv.mode='channel';R['per-channel']=pred(m,fw,X);Q.QConv.mode='float';R['float']=pred(m,fw,X);Q.QConv.mode='tensor'
    if case[0]=='C': pass
    C={'half strength':scaled(m,E,.5),'double strength':scaled(m,E,2.),'reversed':scaled(m,E,-1.),'first half of layers':E[:max(1,len(E)//2)],'second half of layers':E[len(E)//2:],'shuffled values 1':scaled(m,E,1.,1),'shuffled values 2':scaled(m,E,1.,2),'random scale 0.1':noise(m,E,1,.1),'random scale 0.3':noise(m,E,2,.3),'zero 20% of one layer 1':drop(m,3),'zero 20% of one layer 2':drop(m,4),'zero 20% of one layer 3':drop(m,5)}
    for k,e in C.items():
        try: R['cand '+k]=pred(apply(copy.deepcopy(m),e),fw,X)
        except Exception as ex: print('skip',tag,k,ex)
    np.savez_compressed(f'out/{tag}.npz',y=y,split=np.array([a1,a2,a3]),**R);json.dump(info,open(f'out/{tag}.json','w'));H=slice(a1+a2,n)
    print(tag,best_,info['commit'],'| holdout orig %.1f -> scalpel %.1f'%(100*info['orig'],100*info['after']),'| rival %.1f'%(100*np.mean(R['finetune' if case[0]!='A' else 'per-channel'][H]==y[H])),'| check %.1f'%(100*np.mean(R['opt '+best_][H]==y[H])),'%.0fs'%(time.time()-t),flush=True)

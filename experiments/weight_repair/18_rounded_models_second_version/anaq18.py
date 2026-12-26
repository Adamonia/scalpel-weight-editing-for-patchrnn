"""Study 18, part B: GPTQ and AdaRound for the five rounded language models. Choice on guard accuracy, planned test G3. Predictions come from the graphics card (round18.py)."""
import json,numpy as np;from stat6 import mc,holm;from blind14 import RUN;from lmref import calib
Q='/mnt/user-data/uploads/scalpel_runs/gpu_q/';F={'l1_en_0':'l1_en_0','l1_en_1':'l1_en_1','l1_es_0':'l1_es_0','l1_smol_0':'smol','l1_qwen_0':'qwen'};S={v[1]:k for k,v in RUN.items() if v[0]=='A' and v[1] in F};SE={(v[1],v[2]):k for k,v in RUN.items() if v[0]=='E' and v[1] in F};R={}
A=lambda p,y:100*float(np.mean(p==y))
for c,f in F.items():
    q=np.load(Q+f'q_{f}.npz');z=np.load(f'out/A_{c}.npz');y=z['y'].astype(int);n=len(y);G=slice(300,600);H=slice(600,None);O={}
    for k in q.files:
        if k=='not_rounded': continue
        L=q[k].astype(np.float64)[:n];O[k]=L.argmax(1);O[k+' + output bias']=(L+calib(L[:300],y[:300])).argmax(1)
    same=np.mean(q['nearest_max'][:n].argmax(1)==z['original']);W={k:v for k,v in O.items() if k.startswith(('gptq','ada'))};best=max(W,key=lambda k:A(W[k][G],y[G]));kg=A(z['known'][G],y[G]);bg=A(z['bias'][G],y[G])
    full=max([('earlier published repair',kg,z['known']),('output bias',bg,z['bias'])]+[(k,A(v[G],y[G]),v) for k,v in W.items()],key=lambda t:t[1])
    run=np.load(f'blind14runs/{S[c]}/final_predictions.npz');assert (run['y']==y[H]).all();op=run['logits_edited'].argmax(1);ft=np.load(f'out/ftA_{c}.npy')[H]
    d=dict(case=c,n=n-600,same_before=float(same),before=A(z['original'][H],y[H]),opus=A(op,y[H]),known=A(z['known'][H],y[H]),finetune=A(ft,y[H]),not_rounded=A(q['not_rounded'][:n].argmax(1)[H],y[H]),best=best,best_guard=A(W[best][G],y[G]),best_acc=A(W[best][H],y[H]),p_best=mc(W[best][H],op,y[H]),toolbox=full[0],toolbox_acc=A(full[2][H],y[H]),p_toolbox=mc(full[2][H],op,y[H]),options={k:dict(guard=round(A(v[G],y[G]),1),holdout=round(A(v[H],y[H]),1)) for k,v in O.items()})
    for a in('sonnet','haiku'): r=np.load(f'blind14runs/{SE[(c,a)]}/final_predictions.npz')['logits_edited'].argmax(1);d[a]=A(r,y[H]);d['p_'+a]=mc(W[best][H],r,y[H])
    R[c]=d
for k in('p_best','p_toolbox'):
    for d,p in zip(R.values(),holm([d[k] for d in R.values()])): d[k+'_holm']=float(p)
for c,d in R.items(): print(c,'n',d['n'],'same predictions before the edit %.4f'%d['same_before'],{k:round(d[k],1) for k in('not_rounded','before','known','finetune','best_acc','toolbox_acc','opus','sonnet','haiku')},'| best:',d['best'],'(guard %.1f)'%d['best_guard'],'Opus - best %+.1f p=%.2g Holm %.2g'%(d['opus']-d['best_acc'],d['p_best'],d['p_best_holm']),'| toolbox:',d['toolbox'],'Holm %.2g'%d['p_toolbox_holm']);print('     ',{k:tuple(v.values()) for k,v in d['options'].items() if 'bias' not in k})
D=[d['opus']-d['best_acc'] for d in R.values()];print('mean Opus - best rounding method %+.1f'%np.mean(D),'main group (4) %+.1f'%np.mean(D[:4]));json.dump(R,open('resultsq18.json','w'),indent=1)

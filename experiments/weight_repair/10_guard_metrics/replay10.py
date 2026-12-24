"""Study 10: (1) every committed agent edit judged on its own guard part by all rules; (2) holdout gains of the blind runs in four metrics; (3) combined rules against accuracy."""
import json,numpy as np,os,torch,itertools,gc,sys
from metric10 import *;import blind7,blind8;from ana9 import R,D,flip,KS,LL
torch.set_num_threads(2);O={'runs':{},'replay':{}}
for r,d in R.items():
    f=np.load(D(r)+f'{r}/final_predictions.npz');y=f['y'].astype(int);a=f['logits_original'].argmax(1);e=f['logits_edited'].argmax(1);K=max(f['logits_original'].shape[1],y.max()+1);O['runs'][r]=dict(llm=d['llm'],kind=d['kind'],round=d['round'],before=metrics(y,a,K).tolist(),after=metrics(y,e,K).tolist())
G=lambda l,j,q:np.array([next(v['after'][j]-v['before'][j] for v in O['runs'].values() if v['llm']==l and v['kind']==k and v['round']==z) for z in q for k in KS])
print('Gain on the holdout, 14 defective models of rounds 2 and 3');ps=holm([flip(G(l,j,(2,3))) for l in LL for j in range(4)]);O['gain']={}
for i,(l,j) in enumerate(itertools.product(LL,range(4))): g=G(l,j,(2,3));O['gain'][f'{l} {M[j]}']=[g.mean(),ps[i],g.min(),int((g>0).sum())];print(f'{l:7s}{M[j]:18s} {g.mean():+.1f} (p={ps[i]:.4f}) worst {g.min():+.1f} models that rise {(g>0).sum()}/14')
c=[(a,b,j) for a,b in(('opus','sonnet'),('opus','haiku'),('sonnet','haiku')) for j in range(4)];ps=holm([flip(G(a,j,(2,3))-G(b,j,(2,3))) for a,b,j in c])
for (a,b,j),p in zip(c,ps): print(f'{a}-{b} {M[j]:18s} {(G(a,j,(2,3))-G(b,j,(2,3))).mean():+.1f} (p={p:.4f})')
print('all rounds, opus:',[f'{M[j]} {G("opus",j,(1,2,3)).mean():+.1f}, worst {G("opus",j,(1,2,3)).min():+.1f}' for j in range(4)])
def rep(r):
    b=blind7 if r[0]=='r' else blind8;case=b.RUN[r][0];m,fw,X,y,sp,_=b.blind(case);from study7 import pred
    n0,n1=sp[0],sp[0]+sp[1];Xg=X[n0:n1];yg=np.asarray(y[n0:n1]).astype(int);o=pred(m,fw,Xg);s=torch.load(D(r)+f'{r}/edited_model.pt',weights_only=False);s=s if isinstance(s,dict) else s.state_dict();s=s.get('state_dict',s);m.load_state_dict(s);e=pred(m,fw,Xg);K=int(max(yg.max(),o.max(),e.max()))+1;return metrics(yg,o,K),metrics(yg,e,K)
for r,d in R.items():
    if not d['commits']: continue
    try: b,e=rep(r)
    except Exception as x: print('FAIL',r,type(x).__name__,str(x)[:200]);continue
    z=judge(e-b);h=np.array(O['runs'][r]['after'])-np.array(O['runs'][r]['before']);O['replay'][r]=dict(llm=d['llm'],kind=d['kind'],guard=(e-b).tolist(),holdout=h.tolist(),rules=[bool(x) for x in z]);print(r,d['llm'],d['kind'],'guard change',np.round(e-b,1),'holdout change',np.round(h,1),'refused by',[' / '.join(q) for q,x in zip(RU,z) if not x],flush=True);gc.collect()
json.dump(O,open('results_replay10.json','w'),default=float,indent=0)

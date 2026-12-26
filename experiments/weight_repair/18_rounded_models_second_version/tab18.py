"""Numbers for the tables of the article after study 18."""
import json,numpy as np,itertools;from ana9 import R,flip,KS,LL,D;from stat6 import mc,holm;from metric10 import metrics
def ci(x):
    x=np.asarray(x,float);o=[]
    for s in(-1,1):
        a,b=0.,40.
        while b-a>.02: m=(a+b)/2;a,b=(m,b) if flip(x-x.mean()-s*m)>.05 else (a,m)
        o.append(round(float(x.mean()+s*a),1))
    return tuple(o)
P=json.load(open('results_replay10.json'));T=json.load(open('results12.json'));M=['accuracy','balanced','F1','MCC']
G=lambda l,j,q:np.array([next(v['after'][j]-v['before'][j] for v in P['runs'].values() if v['llm']==l and v['kind']==k and v['round']==z) for z in q for k in KS])
q=(2,3);print('TABLE 2',{l:(round(G(l,0,q).mean(),1),p) for l,p in zip(LL,holm([flip(G(l,0,q)) for l in LL]))});C=[('opus','sonnet'),('opus','haiku'),('sonnet','haiku')];print({(a,b):(round((G(a,0,q)-G(b,0,q)).mean(),2),p) for (a,b),p in zip(C,holm([flip(G(a,0,q)-G(b,0,q)) for a,b in C]))})
ps=holm([flip(G(l,j,q)) for l in LL for j in range(4)]);print('TABLE 3',{(l,M[j]):(round(G(l,j,q).mean(),1),float('%.2g'%p)) for (l,j),p in zip(itertools.product(LL,range(4)),ps)},'all four rise for opus',[(G('opus',j,q)>0).sum() for j in range(4)])
nd=[i for i in range(14) if i%7];g={l:G(l,0,q)[nd] for l in LL};print('without D1',{l:(round(v.mean(),1),flip(v)) for l,v in g.items()},[(a,b,round((g[a]-g[b]).mean(),1),float('%.2g'%p)) for (a,b),p in zip(C,holm([flip(g[a]-g[b]) for a,b in C]))]);u=G('opus',0,q).reshape(2,7).mean(0);print('defects as units',u.round(1),flip(u))
print('rounds 1-3',{l:(round(G(l,0,(1,2,3)).mean(),1),flip(G(l,0,(1,2,3)))) for l in LL});import collections
new=[(r,k) for r in(2,3) for k in KS];one=[(1,k) for k in KS];f=lambda r,k:next(v for v in R.values() if v['llm']=='opus' and v['kind']==k and v['round']==r);A=np.array([f(*x)['after'] for x in new]);B=np.array([f(*x)['orig'] for x in new]);tb=np.array([f(*x)['toolbox'] for x in new]);print('before %.1f opus %.1f'%(B.mean(),A.mean()))
N={'toolbox':('toolbox','p_toolbox'),'known':('informed','p_inf'),'finetune':('finetune','p_ft'),'bias':('bias','p_bias')};pp=holm([flip(A-np.array([f(*x)[N[n][0]] for x in new])) for n in N])
for (n,(k,pk)),p in zip(N.items(),pp):
    v=np.array([f(*x)[k] for x in new]);h=holm([f(*x)[pk] for x in new]);print('TABLE 6',n,'mean %.1f share %.0f %% diff %+.1f'%(v.mean(),100*(v-B).mean()/(tb-B).mean(),(A-v).mean()),ci(A-v),'p=%.3g'%p,'better %d worse %d'%(sum(a<.05 and f(*x)['after']>f(*x)[k] for a,x in zip(h,new)),sum(a<.05 and f(*x)['after']<f(*x)[k] for a,x in zip(h,new))))
v=np.array([T[f'{r}{k}']['loo'] for r,k in new]);h=holm([T[f'{r}{k}']['p'] for r,k in new]);print('TABLE 6 reduced mean %.1f share %.0f diff %+.1f'%(v.mean(),100*(v-B).mean()/(tb-B).mean(),(A-v).mean()),ci(A-v),flip(A-v),'better',sum(a<.05 and T[f'{r}{k}']['opus']>T[f'{r}{k}']['loo'] for a,(r,k) in zip(h,new)),'worse',sum(a<.05 and T[f'{r}{k}']['opus']<T[f'{r}{k}']['loo'] for a,(r,k) in zip(h,new)),'units',flip((A-v).reshape(2,7).mean(0)));print('opus share %.0f'%(100*(A-B).mean()/(tb-B).mean()),'without D1 share %.0f diff %.1f'%(100*(A-B)[nd].mean()/(tb-B)[nd].mean(),(A-tb)[nd].mean()),ci((A-tb)[nd]))
x=(A-B),(tb-B);print('share by defect',{k:round(100*(x[0].reshape(2,7)[:,i].mean()/x[1].reshape(2,7)[:,i].mean())) for i,k in enumerate(KS)},'diff',{k:round((A-tb).reshape(2,7)[:,i].mean(),1) for i,k in enumerate(KS)})
for r_,S in(('1',one),('23',new)):
    a=dict(zip(S,holm([f(*x)['p_toolbox'] for x in S])));b=dict(zip(S,holm([T[f'{r}{k}']['p'] for r,k in S])));print('TABLE 7',r_,{x:(round(f(*x)['orig'],1),round(f(*x)['after'],1),round(f(*x)['toolbox'],1),float('%.2g'%a[x]),round(T[f'{x[0]}{x[1]}']['loo'],1),float('%.2g'%b[x])) for x in S if x[1]=='d1'},'others p toolbox',{x:float('%.2g'%a[x]) for x in S if x[1]!='d1'},'p reduced',{x:float('%.2g'%b[x]) for x in S if x[1]!='d1'})
ft=np.array([f(*x)['finetune'] for x in new]);print('fine-tuning without D1',round((A-ft)[nd].mean(),1),flip((A-ft)[nd]));E=[(r,k) for r in(1,2,3,4) for k in KS];d=np.array([T[f'{r}{k}']['opus']-T[f'{r}{k}']['finetune'] for r,k in E]);n2=[i for i in range(28) if i%7];print('fine-tuning rounds 1-4: %.1f p=%.3g, without D1 %.1f p=%.3g'%(d.mean(),flip(d),d[n2].mean(),flip(d[n2])));Q=lambda a,s:np.array([T[f'{r}{k}'][a] for r,k in s]);print('rounds 1-4 opus %.1f before %.1f gain %.1f toolbox %.1f ft %.1f loo %.1f'%tuple(x.mean() for x in(Q('opus',E),Q('before',E),Q('opus',E)-Q('before',E),Q('toolbox',E),Q('finetune',E),Q('loo',E))),'opus-loo %.1f p=%.2g'%((Q('opus',E)-Q('loo',E)).mean(),flip(Q('opus',E)-Q('loo',E))),'opus-toolbox %.1f p=%.2g'%((Q('opus',E)-Q('toolbox',E)).mean(),flip(Q('opus',E)-Q('toolbox',E))))
H=json.load(open('/home/claude/zoo/v18/results_rivals10.json'));print('checks per session',np.mean([d['checks'] for d in R.values() if d['llm']=='opus']),'commits rounds 1-3',sum(d['commits']>0 for d in R.values()))
RU=json.load(open('results_replay10.json'))['replay'];from metric10 import RU as N_;w={r:v for r,v in RU.items() if min(v['holdout'])<-1e-9};print('edits',len(RU),'wrong',{r:np.round(v['holdout'],1).tolist() for r,v in w.items()});
for i,n in enumerate(N_): print(n,'accepted',sum(v['rules'][i] for v in RU.values()),'wrong accepted',[r for r in w if RU[r]['rules'][i]])

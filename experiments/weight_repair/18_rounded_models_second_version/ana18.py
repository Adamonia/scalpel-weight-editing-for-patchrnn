"""Study 18, part A: the new photograph sessions, planned tests G1 and G2."""
import json,numpy as np;from stat6 import mc,holm;from metric10 import metrics;K=json.load(open('key18.json'));N=json.load(open('map18.json'));R=[]
A=lambda p,y:100*float(np.mean(p==y))
for t in N:
    k=K[t];z=np.load(f'runs18/{t}.npz');q=np.load(f"out18/{k['case']}.npz");y=z['y'].astype(int);assert (q['y'][600:]==y).all();a,b=z['logits_original'].argmax(1),z['logits_edited'].argmax(1);ft=np.load(f"out18/ft_{k['case']}.npy")[600:]
    R.append(dict(session=t,**k,before=A(a,y),after=A(b,y),four=[round(float(u-v),1) for u,v in zip(metrics(y,b,100),metrics(y,a,100))],p=mc(a,b,y),toolbox=A(q['toolbox'][600:],y),p_toolbox=mc(q['toolbox'][600:],b,y),formula=A(q['formula'][600:],y),p_formula=mc(q['formula'][600:],b,y),reduced=A(q['reduced'][600:],y),p_reduced=mc(q['reduced'][600:],b,y),bias=A(q['bias'][600:],y),p_bias=mc(q['bias'][600:],b,y),finetune=A(ft,y),p_ft=mc(ft,b,y)))
R.sort(key=lambda r:(r['round'],r['case'],r['agent']))
for r in R: print(r['session'],r['round'],r['case'],r['agent'],r['rule'],'before %.1f after %.1f p=%.1g'%(r['before'],r['after'],r['p']),r['four'],'| toolbox %.1f (p=%.2g) formula %.1f reduced %.1f (p=%.2g) bias %.1f fine-tuning %.1f (p=%.2g)'%tuple(r[k] for k in('toolbox','p_toolbox','formula','reduced','p_reduced','bias','finetune','p_ft')))
M=[next(r for r in R if r['case']==c and r['agent']=='opus' and r['round']<6) for c in('p1','p2','p3','p4','p5','p6')]
for nm,k,v in(('G1 toolbox','p_toolbox','toolbox'),('G2 fine-tuning','p_ft','finetune'),('before','p','before'),('reduced','p_reduced','reduced'),('bias','p_bias','bias')):
    h=holm([m[k] for m in M]);print(nm,'mean difference %+.1f'%np.mean([m['after']-m[v] for m in M]),[(m['case'],m['round'],round(m['after']-m[v],1),float('%.2g'%p)) for m,p in zip(M,h)])
json.dump(R,open('results18.json','w'),indent=1)

"""Study 12 analysis."""
import json,numpy as np;from ana9 import R as R9,flip;from stat6 import mc,holm;R11=json.load(open('results11.json'));KS=[f'd{i}' for i in range(1,8)];T={}
for r in(1,2,3,4):
    for k in KS:
        f=f'out/loo_{r}{k}';J=json.load(open(f+'.json'));p=np.load(f+'.npy')[600:]
        if r<4: d=next(v for v in R9.values() if v['llm']=='opus' and v['kind']==k and v['round']==r);z=np.load(('blind7runs/' if r==1 else 'blind8runs/')+f"{d['run']}/final_predictions.npz");o=dict(opus=d['after'],toolbox=d['toolbox'],bias=d['bias'],finetune=d['finetune'],before=d['orig'],known=d['informed'])
        else: d=next(v for v in R11.values() if v['llm']=='opus' and v['case']==k);z=np.load(f"blind11runs/{d['run']}/final_predictions.npz");o=dict(opus=d['after'][0],toolbox=d['toolbox'][0],bias=d['bias'][0],finetune=d['finetune'][0],before=d['before'][0],known=d['informed'][0])
        y=z['y'];e=z['logits_edited'].argmax(1);assert abs(100*np.mean(e==y)-o['opus'])<1e-6 and abs(J['full'][1]-o['toolbox'])<1e-6 and abs(J['before']-o['before'])<1e-6,(r,k,J,o);o['loo']=100*np.mean(p==y);o['p']=mc(p,e,y);o['pick']=J['loo'][0];o['full_pick']=J['full'][0];T[(r,k)]=o
for nm,q in(('rounds 2+3',(2,3)),('rounds 2-4',(2,3,4)),('all rounds',(1,2,3,4))):
    S=[T[(r,k)] for r in q for k in KS];g=lambda a:np.array([s[a] for s in S]);D=g('opus')-g('loo');print('==',nm,len(S),{a:round(g(a).mean(),1) for a in('before','opus','loo','toolbox','known','bias','finetune')},'opus - loo %.1f p=%.5f wins %d'%(D.mean(),flip(D),(D>0).sum()),'| without d1: %.1f p=%.4f'%((lambda x:(x.mean(),flip(x)))(np.array([T[(r,k)]['opus']-T[(r,k)]['loo'] for r in q for k in KS[1:]]))))
    print('   share of the reference gain reached (opus / toolbox): %.2f'%((g('opus')-g('before')).sum()/(g('toolbox')-g('before')).sum()),'loo gain %.1f p=%.4f'%((g('loo')-g('before')).mean(),flip(g('loo')-g('before'))))
    ps=holm([s['p'] for s in S]);print('   per model: opus better',sum(p<.05 and s['opus']>s['loo'] for p,s in zip(ps,S)),'worse',sum(p<.05 and s['opus']<s['loo'] for p,s in zip(ps,S)),'of',len(S))
for k in KS: print(k,*['r%d before %.1f loo %.1f full %.1f opus %.1f [%s | full: %s]'%(r,*[T[(r,k)][a] for a in('before','loo','toolbox','opus','pick','full_pick')]) for r in(1,2,3,4)],sep='\n   ')
json.dump({f'{r}{k}':v for (r,k),v in T.items()},open('results12.json','w'),default=float,indent=0)

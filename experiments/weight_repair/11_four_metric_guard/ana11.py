"""Study 11 analysis: round 4 (plan 7, study 11)."""
import json,numpy as np,os,re;from stat6 import mc,holm;from metric10 import metrics;from ana9 import flip,R as R9;import blind11;Z='/home/claude/zoo/'
MN=['accuracy','balanced accuracy','macro F1','MCC'];REF={'d1':'P_mobilenetv2_140_7_0','d2':'B_4','d3':'C_0','d4':'D_word_2','d5':'E_2','d6':'F_4','d7':'G_4'};R={};KS=list(REF);LL=['opus','sonnet','haiku']
for r,(c,l) in blind11.RUN.items():
    p=Z+f'blind11runs/{r}/final_predictions.npz'
    if not os.path.exists(p): continue
    f=np.load(p);y=f['y'].astype(int);o=f['logits_original'].argmax(1);e=f['logits_edited'].argmax(1);K=max(f['logits_original'].shape[1],y.max()+1);L=[json.loads(x) for x in open(Z+f'blind11runs/log_{r}.jsonl')]
    a,b=metrics(y,o,K),metrics(y,e,K);d=dict(run=r,case=c,llm=l,n=len(y),before=a.tolist(),after=b.tolist(),gain=(b-a).tolist(),p=mc(o,e,y),commits=json.load(open(Z+f'blind11runs/{r}/state.json'))['n_commits'],checks=0,rollbacks=0,refused=[])
    for x in L:
        g=x['result'].get('guard') if isinstance(x['result'],dict) else None
        if x['call'][0] in('check','commit') and g:
            d['checks']+=1;ch=[g[m][1]-g[m][0] for m in('accuracy','balanced_accuracy','macro_F1','MCC')]
            if 'refused' in str(x['result'].get('commit','')): d['refused'].append(ch)
        d['rollbacks']+=x['call'][0]=='rollback'
    if c in REF:
        q=np.load(Z+f'out/{REF[c]}.npz');J=json.load(open(Z+f'out/{REF[c]}.json'));h=slice(-len(y),None);assert (q['y'][h]==y).all(),r;P={'informed':q['scalpel'] if 'scalpel' in q else q['opt '+J['repair']],'finetune':q['finetune']}
        for nm in('toolbox','bias'): P[nm]=np.load(Z+f'out/{nm}_{REF[c]}.npy')
        for k,v in P.items(): v=v[h].astype(int);d[k]=metrics(y,v,max(K,int(v.max())+1)).tolist();d['p_'+k]=mc(v,e,y)
    R[r]=d
df=[r for r in R if R[r]['case'] in REF]
for k in('p','p_toolbox','p_finetune','p_bias','p_informed'):
    for r,v in zip(df,holm([R[r][k] for r in df])): R[r][k+'_holm']=float(v)
def G(l,j=0): return np.array([next(R[r]['gain'][j] for r in df if R[r]['llm']==l and R[r]['case']==k) for k in KS])
if __name__=='__main__':
    print(len(R),'sessions')
    for r in sorted(R,key=lambda r:(R[r]['case'],LL.index(R[r]['llm']))):
        d=R[r];print(d['case'],r,d['llm'],'acc %.1f -> %.1f'%(d['before'][0],d['after'][0]),'(p=%.1g)'%d.get('p_holm',d['p']),'gain BA %.1f F1 %.1f MCC %.1f'%tuple(d['gain'][1:]),'commits',d['commits'],'checks',d['checks'],'rollbacks',d['rollbacks'],'refused',[np.round(x,1).tolist() for x in d['refused']],*(['| %s %.1f (p=%.1g)'%(k,d[k][0],d['p_'+k+'_holm']) for k in('toolbox','finetune','bias','informed')] if d['case'] in REF else []))
    print('\nPRIMARY (fixed order, each at 0.05)')
    for l in LL: g=G(l);print(f'{l}: mean accuracy gain {g.mean():.1f}, p={flip(g):.4f}; significant {sum(R[r]["p_holm"]<.05 and R[r]["gain"][0]>0 for r in df if R[r]["llm"]==l)}/7; worst {g.min():.1f}; other metrics',[f'{MN[j]} {G(l,j).mean():.1f} (p={flip(G(l,j)):.3f}, worst {G(l,j).min():.1f})' for j in(1,2,3)])
    for a,b in(('opus','sonnet'),('opus','haiku'),('sonnet','haiku')): print(a,'-',b,'%.1f raw p=%.3f'%((G(a)-G(b)).mean(),flip(G(a)-G(b))))
    A=np.array([next(R[r]['after'] for r in df if R[r]['llm']=='opus' and R[r]['case']==k) for k in KS])
    for k in('toolbox','finetune','bias','informed'): B=np.array([next(R[r][k] for r in df if R[r]['case']==c) for c in KS]);print('opus vs',k,[f'{MN[j]} {A[:,j].mean():.1f} vs {B[:,j].mean():.1f} (raw p={flip(A[:,j]-B[:,j]):.2f})' for j in range(4)])
    c=[r for r in R if R[r]['commits']];print('\nGUARD: sessions with a commit',len(c),'| healthy changed',[r for r in c if R[r]['case'][0]=='h'],'| any metric falls by 1 point or more',[r for r in c if min(R[r]['gain'])<=-1],'| any metric falls',[(r,np.round(R[r]['gain'],2).tolist()) for r in c if min(R[r]['gain'])<0])
    print('refused commits',sum(len(R[r]['refused']) for r in R),'of which the accuracy rule would accept',[(r,np.round(x,1).tolist()) for r in R for x in R[r]['refused'] if x[0]>=0])
    print('\nROUNDS 2-4 and 1-4 (description)')
    for l in LL:
        for q in((2,3),(1,2,3)): g=np.concatenate([[d['gain'] for d in R9.values() if d['llm']==l and d['kind'][0]=='d' and d['round'] in q],G(l)]);print(l,'rounds',q,'+4: n',len(g),'mean %.1f, improved %d, p=%.1g'%(g.mean(),(g>0).sum(),flip(g)))
    json.dump(R,open(Z+'results11.json','w'),default=float,indent=0)

"""Study 9 analysis: all 90 blind runs. Confirmatory part = rounds 2 and 3 only (plan 7, study 9)."""
import json,numpy as np,itertools,os;from stat6 import mc,holm;import blind7,blind8;Z='/home/claude/zoo/'
REF={'d1':'P_mobilenetv2_100_6_0','d2':'B_1','d3':'C_1','d4':'D_word_1','d5':'E_1','d6':'F_0','d7':'G_0','2d1':'P_efficientnet_lite0_6_0','2d2':'B_2','2d3':'C_2','2d4':'D_sub_1','2d5':'E_3','2d6':'F_2','2d7':'G_2','3d1':'P_mobilenetv2_140_6_0','3d2':'B_3','3d3':'C_3','3d4':'D_char_1','3d5':'E_4','3d6':'F_3','3d7':'G_3'};R={}
D=lambda r:Z+('blind7runs/' if r[0]=='r' else 'blind8runs/')
for r,(c,l) in sorted({**blind7.RUN,**blind8.RUN}.items()):
    p=D(r)+f'{r}/final_predictions.npz'
    if not os.path.exists(p): print('missing',r);continue
    f=np.load(p);y=f['y'];o=f['logits_original'].argmax(1);e=f['logits_edited'].argmax(1);L=[json.loads(x) for x in open(D(r)+f'log_{r}.jsonl')]
    d=dict(run=r,case=c,llm=l,n=len(y),orig=100*np.mean(o==y),after=100*np.mean(e==y),p=mc(o,e,y),commits=json.load(open(D(r)+f'{r}/state.json'))['n_commits'],refused=sum('refused' in str(x['result'].get('commit','')) for x in L),checks=sum(x['call'][0] in('check','commit') and 'error' not in x['result'] for x in L));d['gain']=d['after']-d['orig']
    if c in REF and os.path.exists(Z+f'out/{REF[c]}.npz'):
        q=np.load(Z+f'out/{REF[c]}.npz');J=json.load(open(Z+f'out/{REF[c]}.json'));h=slice(-len(y),None) if len(q['y'])>=len(y) else None;assert (q['y'][h]==y).all(),r;sc=q['scalpel'][h] if 'scalpel' in q else q['opt '+J['repair']][h]
        d.update(informed=100*np.mean(sc==y),p_inf=mc(sc,e,y),finetune=100*np.mean(q['finetune'][h]==y),p_ft=mc(q['finetune'][h],e,y))
        for nm in('bias','toolbox'): b=np.load(Z+f'out/{nm}_{REF[c]}.npy')[h];d[nm]=100*np.mean(b==y);d['p_'+nm]=mc(b,e,y)
        d['p_toolbox_orig']=mc(o,np.load(Z+f'out/toolbox_{REF[c]}.npy')[h],y)
    d['round']=1 if r[0]=='r' else int(c[0]);d['kind']=c[-2:];R[r]=d

LL=['haiku','sonnet','opus'];KS=[f'd{i}' for i in range(1,8)]
def flip(x,n=18):          # exact two-sided sign-flip test
    x=np.asarray(x,float);x=x[x!=0]
    if len(x)==0: return 1.
    s=np.zeros(1)
    for v in np.abs(x): s=np.concatenate([s-v,s+v])
    return float(np.mean(np.abs(s)>=abs(x.sum())-1e-9))
new=[r for r in R if R[r]['round']>1 and R[r]['kind'][0]=='d'];old=[r for r in R if R[r]['round']==1 and R[r]['kind'][0]=='d']
for g in(new,old):
    for k in('p','p_inf','p_ft','p_bias','p_toolbox'):
        for r,v in zip(g,holm([R[r][k] for r in g])): R[r][k+'_holm']=float(v)
def vec(l,key,rounds): return np.array([next(R[r][key] for r in R if R[r]['llm']==l and R[r]['kind']==k and R[r]['round']==q) for q in rounds for k in KS],float)
if __name__=='__main__':
    for r in sorted(R,key=lambda r:(R[r]['kind'],R[r]['round'],LL.index(R[r]['llm']))):
        d=R[r];print(d['kind'],d['round'],r,d['llm'],'%.1f -> %.1f'%(d['orig'],d['after']),'(p=%.1g)'%d.get('p_holm',d['p']),'commits',d['commits'],'refused',d['refused'],'checks',d['checks'],' '.join('| %s %.1f (p=%.1g)'%(a,d[a],d[b+'_holm']) for a,b in(('informed','p_inf'),('finetune','p_ft'),('bias','p_bias'),('toolbox','p_toolbox')) if a in d))
    for nm,q in(('CONFIRMATORY rounds 2+3',(2,3)),('all rounds',(1,2,3))):
        print('\n==',nm);G={l:vec(l,'gain',q) for l in LL};p=holm([flip(G[l]) for l in LL]);ph=lambda l:sum(R[r]['p_holm']<.05 and R[r]['gain']>0 for r in new+old if R[r]['llm']==l and R[r]['round'] in q)
        for l,v in zip(LL,p): print(f'{l}: mean gain {G[l].mean():.1f} (p={v:.4f}), significant repairs {ph(l)}/{len(G[l])}, worst {G[l].min():.1f}')
        P=list(itertools.combinations(LL,2))
        for (a,b),v in zip(P,holm([flip(G[b]-G[a]) for a,b in P])): print(f'{b} - {a}: {(G[b]-G[a]).mean():+.1f} (p={v:.4f})')
        A=vec('opus','after',q);K=['bias','toolbox','finetune','informed'];X=[A-vec('opus',k,q) for k in K]
        for k,x,v in zip(K,X,holm([flip(x) for x in X])): print(f'opus - {k}: {x.mean():+.1f} (p={v:.4f}); rival mean {(A-x).mean():.1f}, opus mean {A.mean():.1f}; wins {int((x>0).sum())}/{len(x)}')
        for k in KS: print(k,'orig %.1f'%np.mean([R[r]['orig'] for r in R if R[r]['kind']==k and R[r]['round'] in q]),*['%s %.1f'%(l,np.mean([R[r]['after'] for r in R if R[r]['kind']==k and R[r]['round'] in q and R[r]['llm']==l])) for l in LL],*['%s %.1f'%(z,np.mean([R[r][z] for r in R if R[r]['kind']==k and R[r]['round'] in q])) for z in('bias','toolbox','finetune','informed')])
        print('healthy: commits',{l:sum(R[r]['commits']>0 for r in R if R[r]['kind'][0]=='h' and R[r]['round'] in q and R[r]['llm']==l) for l in LL},'of',3*len(q),'| changes',[(r,R[r]['llm'],round(R[r]['gain'],2),'p=%.2g'%R[r]['p']) for r in R if R[r]['kind'][0]=='h' and R[r]['round'] in q and R[r]['commits']])
    json.dump(R,open(Z+'results9.json','w'),default=float,indent=0)

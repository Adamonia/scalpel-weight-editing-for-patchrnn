"""Part B analysis (plan 7). Reads the sealed results of the 30 runs."""
import json,numpy as np,itertools,os;from ana6 import mc,holm;from blind7 import RUN,C;Z='/home/claude/zoo/'
REF={'d1':'P_mobilenetv2_100_6_0','d2':'B_1','d3':'C_1','d4':'D_word_1','d5':'E_1','d6':'F_0','d7':'G_0'};R={}
for r,(c,l) in sorted(RUN.items()):
    p=Z+f'blind7runs/{r}/final_predictions.npz'
    if not os.path.exists(p): print('missing',r);continue
    f=np.load(p);y=f['y'];o=f['logits_original'].argmax(1);e=f['logits_edited'].argmax(1);L=[json.loads(x) for x in open(Z+f'blind7runs/log_{r}.jsonl')]
    d=dict(run=r,case=c,llm=l,n=len(y),orig=100*np.mean(o==y),after=100*np.mean(e==y),p=mc(o,e,y),commits=json.load(open(Z+f'blind7runs/{r}/state.json'))['n_commits'],refused=sum('refused' in str(x['result'].get('commit','')) for x in L),checks=sum(x['call'][0] in('check','commit') and 'error' not in x['result'] for x in L));d['gain']=d['after']-d['orig']
    if c in REF and os.path.exists(Z+f'out/{REF[c]}.npz'):
        q=np.load(Z+f'out/{REF[c]}.npz');J=json.load(open(Z+f'out/{REF[c]}.json'));h=slice(-len(y),None) if len(q['y'])>=len(y) else None;assert (q['y'][h]==y).all(),r;sc=q['scalpel'][h] if 'scalpel' in q else q['opt '+J['repair']][h]
        d.update(informed=100*np.mean(sc==y),p_inf=mc(sc,e,y),finetune=100*np.mean(q['finetune'][h]==y),p_ft=mc(q['finetune'][h],e,y))
        if 'bias only' in q: d['bias']=100*np.mean(q['bias only'][h]==y);d['p_bias']=mc(q['bias only'][h],e,y)
        elif os.path.exists(Z+f'out/bias_{REF[c]}.npy'): b=np.load(Z+f'out/bias_{REF[c]}.npy')[h];d['bias']=100*np.mean(b==y);d['p_bias']=mc(b,e,y)
    R[r]=d
B=[r for r in R if R[r]['case'][0]=='d']
for k in('p','p_inf','p_ft','p_bias'):
    t=[r for r in B if k in R[r]]
    for r,v in zip(t,holm([R[r][k] for r in t])): R[r][k]=float(v)
if __name__=='__main__':
    for r in sorted(R,key=lambda r:(R[r]['case'],R[r]['llm'])):
        d=R[r];print(d['case'],r,d['llm'],'%.1f -> %.1f (p=%.1g)'%(d['orig'],d['after'],d['p']),'commits',d['commits'],'refused',d['refused'],'checks',d['checks'],' '.join('| %s %.1f (p=%.1g)'%(a,d[a],d[b]) for a,b in(('informed','p_inf'),('finetune','p_ft'),('bias','p_bias')) if a in d))
    LL=['haiku','sonnet','opus'];G={l:np.array([next((R[r]['gain'] for r in R if R[r]['case']==c and R[r]['llm']==l),np.nan) for c in REF]) for l in LL}
    for l in LL: print(l,'mean gain %.1f'%np.nanmean(G[l]),np.round(G[l],1),'significant repairs',sum(R[r]['p']<.05 and R[r]['gain']>0 for r in B if R[r]['llm']==l),'/ 7')
    def flip(x): x=x[~np.isnan(x)];s=np.array(list(itertools.product((1,-1),repeat=len(x))))@x;return float(np.mean(np.abs(s)>=abs(x.sum())-1e-9))
    P=[(a,b) for a,b in itertools.combinations(LL,2)];q=holm([flip(G[b]-G[a]) for a,b in P])
    for (a,b),v in zip(P,q): print(b,'-',a,'%.1f'%np.nanmean(G[b]-G[a]),'p=%.3f'%v)
    for l in LL: x=G[l]; print(l,'gain against zero, sign-flip p=%.3f'%flip(x))
    json.dump(R,open(Z+'results7.json','w'),default=float,indent=0)

"""Study 14 analysis: parts B, C, A (what is ready), and the cost table."""
import json,os,csv,numpy as np;from stat6 import mc,holm;from metric10 import metrics;from blind14 import RUN,CC;Z='/home/claude/zoo/';O=Z+'blind14runs/'
def flip(x):
    x=np.asarray(x,float);n=len(x);o=abs(x.sum());B=((np.arange(2**n)[:,None]>>np.arange(n))&1)*2-1;return float((np.abs(B@x)>=o-1e-9).mean())
def ci(x):
    x=np.asarray(x,float);lo=hi=x.mean()
    while flip(x-lo)>.05: lo-=.1
    while flip(x-hi)>.05: hi+=.1
    return round(lo,1),round(hi,1)
S={}
for r,x in RUN.items():
    f=O+r+'/final_predictions.npz'
    if not os.path.exists(f): continue
    q=np.load(f);y=q['y'].astype(int);a,b=q['logits_original'].argmax(1),q['logits_edited'].argmax(1);K=max(q['logits_original'].shape[1],y.max()+1);L=[json.loads(l) for l in open(O+f'log_{r}.jsonl')]
    S[r]=dict(part=x[0],case=x[1],n=len(y),before=metrics(y,a,K).tolist(),after=metrics(y,b,K).tolist(),p=mc(a,b,y),y=y,a=a,b=b,commits=json.load(open(O+r+'/state.json'))['n_commits'],finetunes=sum(l['call'][0]=='finetune' for l in L),checks=sum(l['call'][0] in('check','commit') for l in L),
        files=[any('/ft/' in str(e.get('file','')) for e in json.load(open(O+r+'/state.json'))['committed']),any('/ft/' not in str(e.get('file','')) for e in json.load(open(O+r+'/state.json'))['committed'])],tool_cpu=sum(l.get('cpu',0) for l in L if 'wall' in l),tool_wall=sum(l.get('wall',0) for l in L if 'wall' in l),tool_peak=max([l.get('peak_GB',0) for l in L]))
if __name__=='__main__':
    print('=== B: three sessions for each model of round 4')
    R4=json.load(open(Z+'results11.json'));B=[r for r in S if S[r]['part']=='B'];h=dict(zip(B,holm([S[r]['p'] for r in B])))
    for k in(f'd{i}' for i in range(1,8)):
        o=next(v for v in R4.values() if v['llm']=='opus' and v['case']==k);g=[o['gain'][0]]+[S[r]['after'][0]-S[r]['before'][0] for r in B if S[r]['case']==k];print(k,'before %.1f'%o['before'][0],'gains',[round(v,1) for v in g],'sd %.1f'%np.std(g,ddof=1) if len(g)>1 else '',[f"{r} p={h[r]:.2g} commits {S[r]['commits']}" for r in B if S[r]['case']==k])
    print('=== C: free choice');C=[r for r in S if S[r]['part']=='C'];D={}
    for r in sorted(C,key=lambda r:S[r]['case']):
        c=S[r]['case'];f=Z+f'out/C_{c}.npz'
        if not os.path.exists(f): print(c,r,'%.1f -> %.1f'%(S[r]['before'][0],S[r]['after'][0]),'fine-tuning used',S[r]['files'][0],'edits used',S[r]['files'][1],'(no reference yet)');continue
        q=np.load(f);y=S[r]['y'];H=slice(600,None);assert (q['y'][H]==y).all();acc=lambda p:100*np.mean(p==y);d={k:acc(q[k][H]) for k in('original','bias','known','toolbox','finetune')};d['agent']=acc(S[r]['b']);d['p_ft']=mc(q['finetune'][H],S[r]['b'],y);D[c]=d
        print(c,r,{k:round(v,1) if k!='p_ft' else '%.2g'%v for k,v in d.items()},'fine-tuning committed',S[r]['files'][0],'edits committed',S[r]['files'][1],'trainings',S[r]['finetunes'])
    if len(D)==14:
        g=lambda a,ks:np.array([D[c][a] for c in ks]);KS=sorted(D);K2=[c for c in KS if c[:2]!='c1'];x1,x2=g('agent',KS)-g('finetune',KS),g('agent',K2)-g('finetune',K2);p=holm([flip(x1),flip(x2)])
        print('means',{a:round(g(a,KS).mean(),1) for a in('original','bias','known','toolbox','finetune','agent')});print('C1 agent - fine-tuning %.1f'%x1.mean(),ci(x1),'p=%.4f (Holm %.4f)'%(flip(x1),p[0]));print('C2 without photos %.1f'%x2.mean(),ci(x2),'p=%.4f (Holm %.4f)'%(flip(x2),p[1]))
        for a in('toolbox','bias','known','original'): x=g('agent',KS)-g(a,KS);print('  agent -',a,'%.1f'%x.mean(),ci(x),'raw p=%.4f'%flip(x))
        ph=dict(zip(KS,holm([D[c]['p_ft'] for c in KS])));print('per model: better',[c for c in KS if ph[c]<.05 and D[c]['agent']>D[c]['finetune']],'worse',[c for c in KS if ph[c]<.05 and D[c]['agent']<D[c]['finetune']])
    print('=== A: language models');A={S[r]['case']:r for r in S if S[r]['part']=='A'};M=[c for c in A if c[0]=='l' and 'qwen' not in c];M.sort();hh=dict(zip(M,holm([S[A[c]]['p'] for c in M])));E={}
    for c in M+[c for c in sorted(A) if c not in M]:
        s=S[A[c]];y=s['y'];f=Z+f'out/A_{c}.npz';d=dict(original=s['before'][0],agent=s['after'][0],f1_before=s['before'][2],f1_after=s['after'][2]);acc=lambda p:100*np.mean(p==y)
        if os.path.exists(f): q=np.load(f);d|={k:acc(q[k][600:]) for k in('bias','known')};d['p_known']=mc(q['known'][600:],s['b'],y)
        f=Z+f'out/ftA_{c}.npy'
        if os.path.exists(f): t=np.load(f)[600:];d['finetune']=acc(t);d['p_ft']=mc(t,s['b'],y)
        E[c]=d;print(c,A[c],'n',s['n'],'commits',s['commits'],{k:float('%.3g'%v) if k[0]=='p' else round(float(v),1) for k,v in d.items()},'p=%.2g'%s['p'],'Holm %.2g'%hh[c] if c in hh else 'outside the main group','unchanged' if (s['a']==s['b']).all() else '')
    g=lambda a,ks:np.array([E[c][a] for c in ks]);x1=g('agent',M)-g('original',M);K2=[c for c in M if c[:2]!='l1'];x2=g('agent',K2)-g('original',K2);p=holm([flip(x1),flip(x2)])
    print(len(M),'models. A1 gain %.1f'%x1.mean(),ci(x1),'p=%.5f (Holm %.5f)'%(flip(x1),p[0]));print('A2 without rounding %.1f'%x2.mean(),ci(x2),'p=%.5f (Holm %.5f)'%(flip(x2),p[1]))
    for a in('known','bias','finetune'):
        for nm,ks in(('all',M),('without rounding',K2)):
            if all(a in E[c] for c in ks): x=g('agent',ks)-g(a,ks);print('  agent -',a,nm,'%.1f'%x.mean(),ci(x),'raw p=%.4f'%flip(x),'share of the gain %.0f %%'%(100*(g('agent',ks)-g('original',ks)).mean()/(g(a,ks)-g('original',ks)).mean()))
    print('means',{a:round(float(g(a,M).mean()),1) for a in('original','bias','known','finetune','agent') if all(a in E[c] for c in M)})
    print('=== diagnoses');K=json.load(open(Z+'grade_key14.json'));G=json.load(open('/home/claude/grading14/grades.json'));from collections import Counter
    for p in 'BCA': print(p,'defective',dict(Counter(G[q]['grade'] for q,r in K.items() if RUN[r][0]==p and RUN[r][1][0]!='h')),'healthy',dict(Counter(G[q]['grade'] for q,r in K.items() if RUN[r][0]==p and RUN[r][1][0]=='h')))
    for q,r in K.items():
        if G[q]['grade']!='yes': print(' ',r,RUN[r][1],G[q])

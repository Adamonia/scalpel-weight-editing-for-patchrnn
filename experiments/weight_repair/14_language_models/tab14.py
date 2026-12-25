"""Tables 9, 10 and A1 of the article (markdown), from the result files."""
import sys;from ana14 import *;f=lambda v:f'{v:.1f}';pp=lambda p:'< 0.001' if p<.001 else f'{p:.3f}' if p<.0995 else f'{p:.2f}'
ND=dict(zip([f'd{i}' for i in range(1,8)],['D1 Rounding, 7 bits','D2 Unbalanced','D3 Averaged','D4 Classes later','D5 New line','D6 Leaky column','D7 Grown graph']))
def B():
    R4=json.load(open(Z+'results11.json'));B=[r for r in S if S[r]['part']=='B'];h=dict(zip(B,holm([S[r]['p'] for r in B])));V=[];print('| Defect | Before | Round 4 | Repeat 1 | Repeat 2 | Standard deviation of the gain | Largest p |\n|---|---|---|---|---|---|---|')
    for k in ND:
        o=next(v for v in R4.values() if v['llm']=='opus' and v['case']==k);R=[r for r in B if S[r]['case']==k];a=[o['after'][0]]+[S[r]['after'][0] for r in R];V.append((np.var(a,ddof=1),len(a)-1))
        c=[f(x) for x in a]+(['stopped by the provider'] if len(a)==2 else []);print('|',' | '.join([ND[k],f(o['before'][0]),*c,f(np.std(a,ddof=1)),pp(max(h[r] for r in R))]),'|')
    print('pooled sd',f((sum(v*n for v,n in V)/sum(n for _,n in V))**.5))
def C():
    C=sorted((S[r]['case'],r) for r in S if S[r]['part']=='C');P=[];O=[]
    for c,r in C:
        q=np.load(Z+f'out/C_{c}.npz');y=S[r]['y'];acc=lambda k:100*np.mean(q[k][600:]==y);O.append([acc(k) for k in('original','bias','toolbox','finetune')]+[S[r]['after'][0]]);P.append(mc(q['finetune'][600:],S[r]['b'],y))
    H=holm(P);W={(0,1):'edits',(1,0):'fine-tuning',(1,1):'fine-tuning and edits'};N=ND|{'d1':'D1 Rounding'};print('| Defect | Before | Output bias only | Reference: full toolbox | Fine-tuning | Opus, free choice | p, Opus against fine-tuning | Committed by Opus |\n|---|---|---|---|---|---|---|---|')
    for (c,r),o,p in zip(C,O,H): e=S[r]['files'];print('|',' | '.join([N['d'+c[1]]+(', model 1' if c[2]=='a' else ', model 2')+({'c1a':' (7 bits)','c1b':' (7 bits)'}.get(c,'')),*map(f,o),pp(p),W[int(e[0]),int(e[1])]]),'|')
    m=np.mean(O,0);x=np.array(O)[:,4]-np.array(O)[:,3];print('| Mean |',' | '.join(map(f,m)),'|',pp(holm([flip(x),flip(x[2:])])[0]),'| |')
if __name__=='__main__': B();C()
def Atab():
    A={S[r]['case']:r for r in S if S[r]['part']=='A'};L=[('Rounding, 5 bits',['l1_en_0','l1_en_1','l1_es_0','l1_smol_0']),('Unbalanced (D2)',['l2_en_0','l2_en_1','l2_es_0','l2_es_1']),('Classes later (D4)',['l3_en_0','l3_en_1','l3_es_0','l3_es_1']),('Rounding, 7 bits*',['l1_qwen_0']),('Healthy',['h_en_2','h_es_1'])];NM={'en':'RoBERTa','es':'BETO','smol':'SmolLM2','qwen':'Qwen2.5'};M=[c for _,cs in L[:3] for c in cs]
    X={}
    for _,cs in L:
        for c in cs:
            s=S[A[c]];y=s['y'];acc=lambda p:100*np.mean(p==y);d=dict(b=s['before'][0],a=s['after'][0],p=s['p']);P=Z+f'out/A_{c}.npz'
            if os.path.exists(P): q=np.load(P);d|=dict(o=acc(q['bias'][600:]),k=acc(q['known'][600:]),pk=mc(q['known'][600:],s['b'],y))
            P=Z+f'out/ftA_{c}.npy'
            if os.path.exists(P): t=np.load(P)[600:];d|=dict(f=acc(t),pf=mc(t,s['b'],y))
            X[c]=d
    for k in('p','pk','pf'):
        ks=[c for c in M if k in X[c]]
        for c,v in zip(ks,holm([X[c][k] for c in ks])): X[c]['H'+k]=v
    print('| Defect | Model | Before | Output bias only | Published repair | Fine-tuning | Opus | p, before the edit | p, published repair | p, fine-tuning |\n|---|---|---|---|---|---|---|---|---|---|');g=lambda d,k:f(d[k]) if k in d else '-'
    for t,cs in L:
        n={}
        for i,c in enumerate(cs): d=X[c];l=c.split('_')[1];n[l]=n.get(l,0)+1;m=NM[l]+(f' ({n[l]})' if sum(z.split('_')[1]==l for z in cs)>1 else '');pv=lambda k:pp(d['H'+k]) if 'H'+k in d else pp(d[k]) if k in d else '-';print('|',' | '.join([t,m]+[g(d,k) for k in 'bokfa']+[pv('p'),pv('pk'),pv('pf')]),'|')
    print('| Mean of the 12 models | |',' | '.join(f(np.mean([X[c][k] for c in M])) if all(k in X[c] for c in M) else '-' for k in 'bokfa'))
def cost():
    R=json.load(open('cost14.json'));md=lambda v:float(np.median(v))
    for nm,sel in(('Repeats (B)',lambda r:r['part']=='B'),('Free choice (C)',lambda r:r['part']=='C'),('RoBERTa, BETO (A)',lambda r:r['part']=='A' and 'qwen' not in r['case'] and 'smol' not in r['case']),('Qwen2.5 (A)',lambda r:'qwen' in r['case'])):
        q=[r for r in R if sel(r)];rg=lambda k,d=0,s=1:f"{md([r[k] for r in q])/s:,.{d}f} ({min(r[k] for r in q)/s:,.{d}f} to {max(r[k] for r in q)/s:,.{d}f})";t=[r|{'cpu':r['agent_cpu_s']+r['tool_cpu_s']} for r in q];c=[r['cpu'] for r in t]
        print('|',' | '.join([nm,str(len(q)),rg('tokens',0,1000),rg('calls'),rg('minutes',1),f"{md(c):,.0f} ({min(c):,.0f} to {max(c):,.0f})",f"{max(max(r['agent_peak_GB'],r['tool_peak_GB']) for r in q):.1f}"]),'|')
if __name__=='__main__': Atab();cost()

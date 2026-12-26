"""Study 15 analysis (plan: PLAN15.md): the four-metric guard rule on all models of rounds 1 to 3."""
import json,numpy as np;from collections import Counter;from scipy.stats import fisher_exact;from ana14 import S,flip,ci;from stat6 import holm
R=json.load(open('results9.json'));P=json.load(open('results_replay10.json'))['runs'];Q=json.load(open('results11.json'))
key=lambda v:('' if v['round']==1 else str(v['round']))+(v['case'] if v['case'][0] in 'dh' else v['case'][1:])
old={}
for r,v in R.items():
    if v['llm']=='opus': old[key(v)]=r
def ci(x):
    x=np.asarray(x,float);o=[]
    for s in(-1,1):
        a,b=0.,30.
        while b-a>.02: m=(a+b)/2;a,b=(m,b) if flip(x-x.mean()-s*m)>.05 else (a,m)
        o.append(round(float(x.mean()+s*a),1))
    return tuple(o)
X={S[r]['case']:r for r in S if S[r]['part']=='D'};D=sorted(c for c in X if 'h' not in c);H=sorted(c for c in X if 'h' in c)
wrong=lambda b,a:any(y<x-1e-9 for x,y in zip(b,a))
h=dict(zip(D,holm([S[X[c]]['p'] for c in D])));T=[]
for c in D+H:
    s=S[X[c]];o=P[old[c]];assert np.allclose(o['before'],s['before'],atol=.01),(c,o['before'],s['before'])
    T.append(dict(case=c,run=X[c],old_run=old[c],before=s['before'],after_four=s['after'],after_acc=o['after'],p=s['p'],p_holm=float(h.get(c,1)),commits=s['commits'],checks=s['checks'],old_commits=R[old[c]]['commits'],wrong_four=bool(s['commits'] and wrong(s['before'],s['after'])),wrong_acc=bool(R[old[c]]['commits'] and wrong(o['before'],o['after']))))
    t=T[-1];print(c,X[c],'before %.1f'%s['before'][0],'four %.1f'%s['after'][0],'acc %.1f'%o['after'][0],'gains',[round(b-a,1) for a,b in zip(s['before'],s['after'])],'old',[round(b-a,1) for a,b in zip(o['before'],o['after'])],'Holm p=%.2g'%t['p_holm'],'commits',s['commits'],'WRONG' if t['wrong_four'] else '','OLD WRONG' if t['wrong_acc'] else '')
d=lambda i,cs:np.array([t['after_four'][i]-t['after_acc'][i] for t in T if t['case'] in cs])
N=[c for c in D if c.lstrip('23')!='1' and not c.endswith('d1')]
p=[flip(d(0,D)),flip(d(1,D))];q=holm(p)
for n,i in(('E1 accuracy',0),('E2 balanced accuracy',1)): print(n,len(D),'models: %.2f'%d(i,D).mean(),ci(d(i,D)),'p=%.3f Holm %.3f'%(p[i],q[i]),'| without photographs %.2f'%d(i,N).mean(),ci(d(i,N)),'p=%.3f'%flip(d(i,N)))
g=lambda k,cs,i=0:np.mean([t[k][i] for t in T if t['case'] in cs]);print('means: before %.1f four %.1f acc %.1f'%tuple(g(k,D) for k in('before','after_four','after_acc')),'gain four %.1f acc %.1f'%(g('after_four',D)-g('before',D),g('after_acc',D)-g('before',D)));gg=np.array([t['after_four'][0]-t['before'][0] for t in T if t['case'] in D]);print('gain interval',ci(gg),'p=%.2g'%flip(gg))
print('significant gains',sum(t['p_holm']<.05 and t['after_four'][0]>t['before'][0] for t in T),'of',len(D));print('healthy changed: four',[t['case'] for t in T if t['case'] in H and t['commits']],'acc',[t['case'] for t in T if t['case'] in H and t['old_commits']])
a,b=sum(t['commits']>0 for t in T),sum(t['wrong_four'] for t in T);e,f=sum(t['old_commits']>0 for t in T),sum(t['wrong_acc'] for t in T);print(f'Opus same 30 models: four {b} of {a}; accuracy {f} of {e}; Fisher p=%.3f'%fisher_exact([[b,a-b],[f,e-f]])[1])
# all sessions
A=[(r,wrong(P[r]['before'],P[r]['after'])) for r in R if R[r]['commits']];F=[(r,wrong(v['before'],v['after'])) for r,v in Q.items() if v['commits']]+[(r,wrong(s['before'],s['after'])) for r,s in S.items() if s['commits']]
wa,wf=sum(x[1] for x in A),sum(x[1] for x in F);print('all sessions: accuracy',wa,'of',len(A),[x[0] for x in A if x[1]],'four',wf,'of',len(F),[x[0] for x in F if x[1]],'Fisher p=%.3f'%fisher_exact([[wa,len(A)-wa],[wf,len(F)-wf]])[1])
wo=lambda b,a:a[0]<b[0]-1e-9
print('accuracy lower: acc rule',[r for r in R if R[r]['commits'] and wo(P[r]['before'],P[r]['after'])])
ref=0
for c in X:
    for l in open(f'blind14runs/log_{X[c]}.jsonl'):
        l=json.loads(l)
        if l['call'][0]=='commit' and str(l['result'].get('commit','')).startswith('refused'): ref+=1;print('refused',c,l['result']['commit'])
print('refused commits',ref);json.dump(T,open('results15.json','w'),indent=1)
print('=== the two rules on each guard check of study 15')
M='accuracy balanced_accuracy macro_F1 MCC'.split();n=0
for c in X:
    for l in open(f'blind14runs/log_{X[c]}.jsonl'):
        l=json.loads(l)
        if l['call'][0] in('check','commit') and 'guard' in l['result']:
            n+=1;g=l['result']['guard'];e=l['result']['diag'];ok=e['accuracy'][1]>=e['accuracy'][0];four=ok and all(g[k][1]>g[k][0] for k in M);acc=ok and g['accuracy'][1]>=g['accuracy'][0]
            if not four: print(c,X[c],l['call'][0],'accuracy rule','accepts' if acc else 'refuses',{k:g[k] for k in M})
print('guard checks',n)
from stat6 import mc
pp=[];W={1:'blind7runs/',2:'blind8runs/',3:'blind8runs/'}
import glob
for t in T:
    if t['case'] not in D: continue
    f=glob.glob(f"*/{t['old_run']}/final_predictions.npz");assert len(f)==1,f;q=np.load(f[0]);s=S[t['run']];assert (q['y']==s['y']).all();b=q['logits_edited'].argmax(1);assert abs(100*(b==s['y']).mean()-t['after_acc'][0])<.01;t['p_vs_acc']=mc(b,s['b'],s['y']);pp.append(t)
for t,v in zip(pp,holm([t['p_vs_acc'] for t in pp])): t['p_vs_acc_holm']=float(v);print(t['case'],'%.1f'%t['before'][0],'acc %.1f'%t['after_acc'][0],'four %.1f'%t['after_four'][0],'Holm p=%.2g'%v)
print('only the two clear wrong edits: Fisher p=%.3f'%fisher_exact([[2,39],[0,len(F)]])[1]);K=json.load(open('grade_key15.json'));G=json.load(open('/home/claude/grading15/grades.json'));print('causes',Counter((G[q]['grade'],'h' in S[r]['case']) for q,r in K.items()))
json.dump(T,open('results15.json','w'),indent=1)

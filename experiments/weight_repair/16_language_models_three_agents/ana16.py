"""Study 16 analysis (plan: PLAN16.md): Sonnet and Haiku on the language models."""
import json,os,numpy as np;from collections import Counter;from ana14 import S,flip;from stat6 import mc,holm;from blind14 import RUN
def ci(x):
    x=np.asarray(x,float);o=[]
    for s in(-1,1):
        a,b=0.,80.
        while b-a>.02: m=(a+b)/2;a,b=(m,b) if flip(x-x.mean()-s*m)>.05 else (a,m)
        o.append(round(float(x.mean()+s*a),1))
    return tuple(o)
T={'opus':{S[r]['case']:r for r in S if S[r]['part']=='A'}};
for r in S:
    if S[r]['part']=='E': T.setdefault(RUN[r][2],{})[S[r]['case']]=r
M=sorted(c for c in T['opus'] if c[0]=='l' and 'qwen' not in c);X=M+[c for c in sorted(T['opus']) if c not in M];ok=all(c in T[a] for a in T for c in X);print('complete',ok)
H={a:dict(zip([c for c in M if c in T[a]],holm([S[T[a][c]]['p'] for c in M if c in T[a]]))) for a in T};R={}
for c in X:
    o=S[T['opus'][c]];R[c]={'before':o['before'][0]};print(c,'before %.1f'%o['before'][0],end=' ')
    for a in('opus','sonnet','haiku'):
        if c not in T[a]: print(a,'-',end=' ');continue
        s=S[T[a][c]];assert (s['y']==o['y']).all() and abs(s['before'][0]-o['before'][0])<.01;w=s['commits'] and any(y<x-1e-9 for x,y in zip(s['before'],s['after']));R[c][a]=dict(run=T[a][c],after=s['after'],before=s['before'],commits=s['commits'],checks=s['checks'],p=s['p'],p_holm=float(H[a][c]) if c in H[a] else None,p_vs_opus=mc(s['b'],o['b'],o['y']),wrong=bool(w));print('| %s %.1f p=%.2g commits %d%s'%(a,s['after'][0],H[a].get(c,s['p']),s['commits'],' WRONG' if w else ''),end=' ')
    print()
if ok:
    g=lambda a,cs=M:np.array([R[c][a]['after'][0]-R[c]['before'] for c in cs]);q=dict(zip(('sonnet','haiku'),holm([flip(g(a)) for a in('sonnet','haiku')])));print('means before %.1f'%np.mean([R[c]['before'] for c in M]),{a:round(float(np.mean([R[c][a]['after'][0] for c in M])),1) for a in T})
    for a in('sonnet','haiku'): print('F1',a,'gain %.1f'%g(a).mean(),ci(g(a)),'raw p=%.5f Holm %.5f'%(flip(g(a)),q[a]),'significant models',sum(R[c][a]['p_holm']<.05 and R[c][a]['after'][0]>R[c]['before'] for c in M))
    d={a:g('opus')-g(a) for a in q};h=holm([flip(d[a]) for a in d])
    for a,v in zip(d,h): print('F2 opus -',a,'%.1f'%d[a].mean(),ci(d[a]),'raw p=%.5f Holm %.5f'%(flip(d[a]),v))
    L1=[c for c in M if c[:2]=='l1'];L23=[c for c in M if c[:2]!='l1']
    for n,k in(('rounded',L1),('other',L23)): print(n,{a:round(float(g(a,k).mean()),1) for a in T},'opus-sonnet p=%.3f opus-haiku p=%.3f (not corrected)'%(flip(g('opus',k)-g('sonnet',k)),flip(g('opus',k)-g('haiku',k))))
    for a in q: ph=dict(zip(M,holm([R[c][a]['p_vs_opus'] for c in M])));print('per model opus better than',a,[c for c in M if ph[c]<.05 and R[c]['opus']['after'][0]>R[c][a]['after'][0]],'worse',[c for c in M if ph[c]<.05 and R[c]['opus']['after'][0]<R[c][a]['after'][0]]);[R[c][a].__setitem__('p_vs_opus_holm',float(ph[c])) for c in M]
    if os.path.exists('/home/claude/grading16/grades.json'):
        K=json.load(open('grade_key16.json'));G=json.load(open('/home/claude/grading16/grades.json'));N={r:G[q]['grade'] for q,r in K.items()}
        for a in T: print('causes',a,'main 12:',dict(Counter(N.get(T[a][c]) for c in M)),'others',{c:N.get(T[a][c]) for c in X if c not in M})
        from scipy.stats import binomtest
        for a in q: i=sum(N[T['opus'][c]]=='yes' and N[T[a][c]]!='yes' for c in M);j=sum(N[T['opus'][c]]!='yes' and N[T[a][c]]=='yes' for c in M);print('named by opus only',i,'by',a,'only',j,'p=%.4f'%(binomtest(i,i+j).pvalue if i+j else 1))
    json.dump(R,open('results16.json','w'),indent=1)

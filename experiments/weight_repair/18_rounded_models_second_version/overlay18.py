"""Study 18: a copy of the study folder (v18) in which the old photograph sessions and references are replaced by the new ones. The analysis scripts of the rounds then run without a change of their code (only the folder name is different)."""
import os,sys,json,glob,shutil,re,numpy as np;Z='/home/claude/zoo/';V=Z+'v18/';os.makedirs(V,exist_ok=True)
MAP={('p1','haiku','accuracy'):'r08',('p1','sonnet','accuracy'):'r26',('p1','opus','accuracy'):'r25',('p2','haiku','accuracy'):'s05',('p2','sonnet','accuracy'):'s28',('p2','opus','accuracy'):'s27',('p3','haiku','accuracy'):'s49',('p3','sonnet','accuracy'):'s37',('p3','opus','accuracy'):'s51',
 ('p4','haiku','four',4):'t16',('p4','sonnet','four',4):'t32',('p4','opus','four',4):'t09',('p1','opus','four',6):'x02',('p2','opus','four',6):'x03',('p3','opus','four',6):'x26',('p5','opus','four+ft'):'v03',('p6','opus','four+ft'):'v01'}
K=json.load(open(Z+'key18.json'));N={};five=iter(('u12','u02'))
for t,k in sorted(K.items()):
    if k['round']==0: continue
    a=(k['case'],k['agent'],k['rule']);N[t]=MAP.get(a) or MAP.get(a+(k['round'],)) or next(five)
assert len(set(N.values()))==19;json.dump(N,open(Z+'map18.json','w'),indent=1)
def link(s,d):
    if os.path.lexists(d): os.remove(d) if not os.path.isdir(d) or os.path.islink(d) else shutil.rmtree(d)
    os.symlink(s,d)
for D in('blind7runs','blind8runs','blind11runs','blind14runs','out','out9'):
    os.makedirs(V+D,exist_ok=True)
    for f in os.listdir(Z+D): link(Z+D+'/'+f,V+D+'/'+f)
for f in glob.glob(Z+'*.json')+glob.glob(Z+'*.csv'): link(f,V+os.path.basename(f))
for f in ('results9.json','results11.json','results12.json','results14.json','results15.json','results16.json','results_replay10.json','results_rivals10.json','results_metric10.json','results40.json'):
    if os.path.lexists(V+f): os.remove(V+f)
    if f in('results_replay10.json',): shutil.copy(Z+f,V+f)
for f in glob.glob(Z+'*.py'): open(V+os.path.basename(f),'w').write(open(f).read().replace('/home/claude/zoo/','/home/claude/zoo/v18/').replace("'/home/claude/zoo'","'/home/claude/zoo/v18'"))
P9=V+'ana9.py';q=open(P9).read();a=q.index('def flip(x');b=q.index('new=[r for r in R');q=q[:a]+'''def flip(x,n=18):          # exact two-sided sign-flip test; the two halves of the values are combined by a sorted search, so 28 values need little memory
    x=np.asarray(x,float);x=x[x!=0]
    if len(x)==0: return 1.
    def sums(v):
        s=np.zeros(1)
        for u in np.abs(v): s=np.concatenate([s-u,s+u])
        return s
    a,b=sums(x[:len(x)//2]),np.sort(sums(x[len(x)//2:]));t=abs(x.sum())-1e-9;return float(((len(b)-np.searchsorted(b,t-a,'left')).sum()+np.searchsorted(b,-t-a,'right').sum())/(len(a)*len(b)))
'''+q[b:];open(P9,'w').write(q)
def fold(r): return V+{'r':'blind7runs/','s':'blind8runs/','t':'blind11runs/'}.get(r[0],'blind14runs/')
R=Z+'pcruns/runs/'
for t,r in N.items():
    D=fold(r)
    for q in(r,f'log_{r}.jsonl',f'{r}_end.json'):
        if os.path.lexists(D+q): os.remove(D+q) if not os.path.isdir(D+q) or os.path.islink(D+q) else shutil.rmtree(D+q)
    os.makedirs(D+r);z=np.load(Z+f'runs18/{t}.npz');np.savez_compressed(D+r+'/final_predictions.npz',ids=np.arange(600,1000),y=z['y'],logits_original=z['logits_original'],logits_edited=z['logits_edited'])
    S=json.load(open(R+t+'/state.json'))
    for e in S['committed']:
        if e.get('file'): e['file']=e['file'].replace('\\','/')
    json.dump(S,open(D+r+'/state.json','w'));shutil.copy(R+f'log_{t}.jsonl',D+f'log_{r}.jsonl');shutil.copy(R+f'{t}_end.json',D+f'{r}_end.json')
REF={'p1':'P_mobilenetv2_100_6_0','p2':'P_efficientnet_lite0_6_0','p3':'P_mobilenetv2_140_6_0','p4':'P_mobilenetv2_140_7_0'};LO={'p1':'1d1','p2':'2d1','p3':'3d1','p4':'4d1'};C5={'p5':'c1a','p6':'c1b'}
def put(f,w):
    if os.path.lexists(f): os.remove(f)
    w(f)
for p in('p1','p2','p3','p4','p5','p6'):
    q=np.load(Z+f'out18/{p}.npz');J=json.load(open(Z+f'out18/{p}.json'));ft=np.load(Z+f'out18/ft_{p}.npy');y=q['y'].astype(int);A=lambda v:100*float(np.mean(v[600:]==y[600:]))
    if p in REF:
        n=REF[p];d=dict(y=y,split=np.array([300,300,400]),orig=q['original'],scalpel=q['formula'],finetune=ft,**{'bias only':q['bias'],'opt statistics':q['formula']});put(V+f'out/{n}.npz',lambda f:np.savez_compressed(f,**d));put(V+f'out/{n}.json',lambda f:json.dump(dict(tag=n,repair='statistics'),open(f,'w')))
        put(V+f'out/bias_{n}.npy',lambda f:np.save(f,q['bias']));put(V+f'out/toolbox_{n}.npy',lambda f:np.save(f,q['toolbox']));put(V+f'out/loo_{LO[p]}.npy',lambda f:np.save(f,q['reduced']));put(V+f'out/loo_{LO[p]}.json',lambda f:json.dump(dict(case=p,full=[J['full'][0],A(q['toolbox'])],loo=[J['reduced'][0],A(q['reduced'])],before=A(q['original'])),open(f,'w')))
    else:
        c=C5[p];n={'p5':'P_mobilenetv2_100_7_0','p6':'P_efficientnet_lite0_7_0'}[p];d=dict(y=y,split=np.array([300,300,400]),orig=q['original'],scalpel=q['formula'],finetune=ft,**{'bias only':q['bias'],'opt statistics':q['formula']});put(V+f'out/{n}.npz',lambda f:np.savez_compressed(f,**d));put(V+f'out/{n}.json',lambda f:json.dump(dict(tag=n,repair='statistics'),open(f,'w')));put(V+f'out/C_{c}.npz',lambda f:np.savez_compressed(f,y=y,original=q['original'],bias=q['bias'],known=q['formula'],toolbox=q['toolbox'],finetune=ft))
print('ok',len(N))
# grades of the replaced sessions
GN={K_:v['grade'] for K_,v in ((json.load(open(Z+'grade_key18.json'))[q],g) for q,g in json.load(open('/home/claude/grading18/grades.json')).items())};GR={r:dict(grade=GN[t],reason='study 18') for t,r in N.items()}
for d,k in(('grading','grade_key.json'),('grading9','grade_key9.json'),('grading11','grade_key11.json'),('grading14','grade_key14.json'),('grading15','grade_key15.json'),('grading16','grade_key16.json')):
    g=json.load(open(f'/home/claude/{d}/grades.json'));q=json.load(open(Z+k));os.makedirs(V+d,exist_ok=True)
    for x,r in q.items():
        if r in GR: g[x]=GR[r]
    json.dump(g,open(V+d+'/grades.json','w'))
for f in glob.glob(V+'*.py'): s=open(f).read(); open(f,'w').write(s.replace('/home/claude/grading','/home/claude/zoo/v18/grading'))
# four metrics of the replaced sessions of rounds 1 to 3, and the judgement of all guard rules on their edits
sys.path.insert(0,Z);from metric10 import metrics,judge
P=json.load(open(V+'results_replay10.json'))
for t,r in N.items():
    if r[0] not in 'rs': continue
    z=np.load(Z+f'runs18/{t}.npz');y=z['y'].astype(int);b,a=(metrics(y,z[k].argmax(1),100) for k in('logits_original','logits_edited'));P['runs'][r]=dict(llm=K[t]['agent'],kind='d1',round=K[t]['round'],before=b.tolist(),after=a.tolist());P['replay'].pop(r,None)
    if json.load(open(R+t+'/state.json'))['n_commits']: yg=z['y600'][300:].astype(int);u,v=(metrics(yg,z[k][300:],100) for k in('diag_guard_original','diag_guard_edited'));P['replay'][r]=dict(llm=K[t]['agent'],kind='d1',guard=(v-u).tolist(),holdout=(a-b).tolist(),rules=[bool(x) for x in judge(v-u)])
json.dump(P,open(V+'results_replay10.json','w'));print('replay',len(P['runs']),len(P['replay']))

TG={'p1':'P_mobilenetv2_100_6_0','p2':'P_efficientnet_lite0_6_0','p3':'P_mobilenetv2_140_6_0','p4':'P_mobilenetv2_140_7_0','p5':'P_mobilenetv2_100_7_0','p6':'P_efficientnet_lite0_7_0'}
for p,n in TG.items():
    if os.path.exists(Z+f'out18/cand_{p}.npz'): put(V+f'out9/{n}.npz',lambda f:shutil.copy(Z+f'out18/cand_{p}.npz',f))
    else: print('no prepared edits yet',p)

for f in('guard9.py','metric10.py'):          # the 14 models of part C (out/C_c*.npz) do not belong to the 40 models of the guard test
    s=open(V+f).read();s=s.replace("sorted(glob.glob('out/[BCDE]_*.npz'))","[q for q in sorted(glob.glob('out/[BCDE]_*.npz')) if '/C_c' not in q]");open(V+f,'w').write(s)

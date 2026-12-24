"""Study 10: rivals in four metrics on the holdout, 14 confirmatory models and all 21 (added as a check after the main result was seen)."""
from metric10 import *;from ana9 import R,D,REF,flip,KS;Z='/home/claude/zoo/';T={}
for r,d in R.items():
    if d['llm']!='opus' or d['kind'][0]!='d': continue
    f=np.load(D(r)+f'{r}/final_predictions.npz');y=f['y'].astype(int);h=slice(-len(y),None);ref=REF[d['case']];q=np.load(Z+f'out/{ref}.npz');J=json.load(open(Z+f'out/{ref}.json'))
    P={'before':f['logits_original'].argmax(1),'opus':f['logits_edited'].argmax(1),'informed':(q['scalpel'] if 'scalpel' in q else q['opt '+J['repair']])[h],'fine-tuning':q['finetune'][h],'toolbox':np.load(Z+f'out/toolbox_{ref}.npy')[h],'bias only':np.load(Z+f'out/bias_{ref}.npy')[h]}
    K=1+max(int(y.max()),*[int(p.max()) for p in P.values()]);T[(d['kind'],d['round'])]={k:metrics(y,p.astype(int),K) for k,p in P.items()}
for nm,rd in(('rounds 2+3',(2,3)),('all',(1,2,3))):
    print('==',nm)
    for j,m in enumerate(M):
        A={k:np.array([T[(d,q)][k][j] for q in rd for d in KS]) for k in P};V=['informed','fine-tuning','toolbox','bias only'];p=holm([flip(A['opus']-A[v]) for v in V]);print(m,{k:round(a.mean(),1) for k,a in A.items()},'| opus minus',{v:f'{(A["opus"]-A[v]).mean():+.1f} p={x:.2f}' for v,x in zip(V,p)})
print('D4 per model');[print(k,{a:np.round(v,1).tolist() for a,v in x.items()}) for k,x in T.items() if k[0]=='d4']
json.dump({f'{k[0]}_{k[1]}':{a:v.tolist() for a,v in x.items()} for k,x in T.items()},open('results_rivals10.json','w'),indent=0)

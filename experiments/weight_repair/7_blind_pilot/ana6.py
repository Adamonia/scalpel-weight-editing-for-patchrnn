import json,numpy as np;from scipy.stats import binomtest
Z='/home/claude/zoo/';K={'b1':'A_efficientnet_lite0_6_0','b2':'B_0','b3':'C_0','b4':'D_sub_0','b5':'E_0','b6':None}
def mc(a,b,y): x=int(((a==y)&(b!=y)).sum());z=int(((a!=y)&(b==y)).sum());return binomtest(x,x+z,.5).pvalue if x+z else 1.
def holm(p):
    o=np.argsort(p);q=np.empty(len(p));r=0
    for i,j in enumerate(o): r=max(r,(len(p)-i)*p[j]);q[j]=min(1,r)
    return q
import os
T=[t for t in K if os.path.exists(Z+f'blindruns/{t}/FINAL.json')];R={}
for t in T:
    f=np.load(Z+f'blindruns/{t}/final_predictions.npz');y=f['y'];o=f['logits_original'].argmax(1);e=f['logits_edited'].argmax(1);J=json.load(open(Z+f'blindruns/{t}/FINAL.json'));L=[json.loads(l) for l in open(Z+f'blindruns/log_{t}.jsonl')]
    r=dict(n=len(y),orig=100*np.mean(o==y),agent=100*np.mean(e==y),p=mc(o,e,y),commits=J['n_commits'],refused=sum('refused' in str(l['result'].get('commit','')) for l in L),checks=sum(l['call'][0] in('check','commit') and 'error' not in l['result'] for l in L),params=sorted({d['name'] for d in J['weight_diff']}))
    if K[t]:
        q=np.load(Z+f'out/{K[t]}.npz');rep=json.load(open(Z+f'out/{K[t]}.json'))['repair'];h=slice(-len(y),None);assert (q['y'][h]==y).all() and (q['orig'][h]==o).mean()>.99
        i=q['opt '+rep][h];v=q['per-channel' if t=='b1' else 'finetune'][h];r.update(informed=100*np.mean(i==y),p_inf=mc(i,e,y),rival=100*np.mean(v==y),p_riv=mc(v,e,y))
    R[t]=r
for k in('p','p_inf','p_riv'):
    ts=[t for t in T if k in R[t]]
    for t,q in zip(ts,holm([R[t][k] for t in ts])): R[t][k+'_holm']=q
for t in T: r=R[t];print(t,{k:(round(float(v),2) if k in('orig','agent','informed','rival') else (f'{v:.1e}' if k.startswith('p') and k!='params' else v)) for k,v in r.items() if k!='params'},len(r['params']),r['params'][:6])

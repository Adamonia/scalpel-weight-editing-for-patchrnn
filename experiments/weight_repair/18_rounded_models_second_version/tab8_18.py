"""Study 18: the language model table with GPTQ and AdaRound in the published repairs of the rounded models (choice on guard accuracy)."""
import json,numpy as np;from stat6 import mc,holm
Q=json.load(open('resultsq18.json'));R=json.load(open('resultsA_known.json')) if 0 else None
from itertools import product
def flip(x): x=np.asarray(x,float);s=np.array(list(product([1,-1],repeat=len(x))));return float(np.mean(np.abs(s@x)>=abs(x.sum())-1e-9))
def ci(x):
    x=np.asarray(x,float);g=np.arange(np.floor(x.min()*10)/10,np.ceil(x.max()*10)/10+.05,.1);s=np.array(list(product([1,-1],repeat=len(x))));k=[t for t in g if np.mean(np.abs(s@(x-t))>=abs((x-t).sum())-1e-9)>.05];return round(min(k),1),round(max(k),1)
T=dict(l2_en_0=(63.3,70.8,70.7,77.7,68.9,.0145),l2_en_1=(60.6,72.8,70.0,77.8,69.1,.0699),l2_es_0=(66.7,75.8,73.8,75.9,68.8,1.92e-5),l2_es_1=(65.7,75.9,69.6,76.9,68.5,.341),l3_en_0=(55.5,67.8,59.5,71.1,60.9,.00609),l3_en_1=(66.1,71.3,69.2,72.2,69.2,1.),l3_es_0=(65.8,75.7,69.1,75.7,67.7,.253),l3_es_1=(66.7,75.8,71.2,75.7,71.3,1.))
rows=[(c,Q[c]['before'],None,Q[c]['best_acc'],None,Q[c]['opus'],Q[c]['p_best']) for c in('l1_en_0','l1_en_1','l1_es_0','l1_smol_0')]+[(c,*v[:5],v[5]) for c,v in T.items()]
h=holm([r[6] for r in rows])
for r,p in zip(rows,h): print(r[0],'published %.1f opus %.1f diff %+.1f Holm12 %.2g'%(r[3],r[5],r[5]-r[3],p))
o=np.array([r[5] for r in rows]);k=np.array([r[3] for r in rows]);b=np.array([r[1] for r in rows]);d=o-k
print('means before %.1f published %.1f opus %.1f | opus-published %.1f'%(b.mean(),k.mean(),o.mean(),d.mean()),ci(d),'p=%.2g'%flip(d),'share of published gain %.0f %%'%(100*(o-b).sum()/(k-b).sum()))
print('rounded 4: means',b[:4].mean(),k[:4].mean(),o[:4].mean(),'diff',d[:4].mean(),flip(d[:4]))
g=np.array([Q[c]['opus']-Q[c]['best_acc'] for c in Q]);print('five rounded',g.mean(),ci(g),flip(g))
for c in('l1_en_0','l1_en_1','l1_es_0','l1_smol_0','l1_qwen_0'):
    d=Q[c];print(c,{k:(round(v,4) if isinstance(v,float) else v) for k,v in d.items() if k!='options'});print('   without bias:',{k:v for k,v in d['options'].items() if 'gptq' in k or 'ada' in k})

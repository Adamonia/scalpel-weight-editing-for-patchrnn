"""Study 18: table of the six photograph models (planned tests G1 and G2, and the limits as a description)."""
import json,numpy as np;from stat6 import holm
from itertools import product
flip=lambda x:float(np.mean(np.abs(np.array(list(product([1,-1],repeat=len(x))))@np.asarray(x))>=abs(sum(x))-1e-9))
S={'p1':'z02','p2':'z14','p3':'z08','p4':'z03','p5':'z15','p6':'z07'};R={r['session']:r for r in json.load(open('results18.json'))};L={c:json.load(open(f'out18/lim_{c}.json')) for c in S};C=list(S)
h=lambda v:holm(v);g=lambda k:[R[S[c]][k] for c in C]
P=dict(before=h(g('p')),toolbox=h(g('p_toolbox')),finetune=h(g('p_ft')),limit=h([L[c]['p_opus_limit'] for c in C]),original=h([L[c]['p_opus_original'] for c in C]))
for i,c in enumerate(C): r=R[S[c]];print(c,'before %.2f opus %.2f (%.2g) toolbox %.2f (%.2g) ft %.2f (%.2g) limit %.2f (%.2g, %s) original %.2f (%.2g) reduced %.2f bias %.2f'%(r['before'],r['after'],P['before'][i],r['toolbox'],P['toolbox'][i],r['finetune'],P['finetune'][i],L[c]['holdout'],P['limit'][i],L[c]['best'],L[c]['original'],P['original'][i],r['reduced'],r['bias']))
m=lambda v:float(np.mean(v));o=g('after');l=[L[c]['holdout'] for c in C];u=[L[c]['original'] for c in C]
print('means before %.1f opus %.1f toolbox %.1f ft %.1f limit %.1f original %.1f reduced %.1f bias %.1f'%(m(g('before')),m(o),m(g('toolbox')),m(g('finetune')),m(l),m(u),m(g('reduced')),m(g('bias'))))
for n,v in(('before',g('before')),('toolbox',g('toolbox')),('ft',g('finetune')),('limit',l),('original',u),('reduced',g('reduced')),('bias',g('bias'))): d=np.array(o)-np.array(v);print('opus -',n,'%+.2f'%d.mean(),'sign-flip p=%.3g'%flip(d))

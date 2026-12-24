"""Checks added after the results: per-channel rounding against the agents on d1; the guard rules on the committed edits."""
import json,numpy as np;from ana6 import mc;from blind7 import RUN
q=np.load('out/P_mobilenetv2_100_6_0.npz')
for r in('r25','r26'):
    f=np.load(f'blind7runs/{r}/final_predictions.npz');y=f['y'];e=f['logits_edited'].argmax(1)
    for k in('per-channel','float'): print(r,RUN[r][1],'%.1f'%(100*np.mean(e==y)),k,'%.1f'%(100*np.mean(q[k][600:]==y)),'p=%.2g'%mc(q[k][600:],e,y))
for r,(c,l) in sorted(RUN.items()):
    for z in open(f'blind7runs/log_{r}.jsonl'):
        z=json.loads(z)
        if z['call'][0]=='commit' and z['result'].get('commit')=='accepted': g=z['result']['guard'];print(r,c,l,'guard',g['accuracy_before'],'->',g['accuracy_after'],'| rule "must rise":','accept' if g['accuracy_after']>g['accuracy_before'] else 'REFUSE')

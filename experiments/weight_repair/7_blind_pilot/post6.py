import numpy as np,json;from ana6 import mc
f=np.load('blindruns/b1/final_predictions.npz');y=f['y'];e=f['logits_edited'].argmax(1);r=np.load('out/relu6.npz');assert (r['y']==y).all()
for k in r.files:
    if k!='y' and 'efficient' in k: print(k,'%.1f'%(100*np.mean(r[k]==y)),'agent %.1f'%(100*np.mean(e==y)),'p=%.1e'%mc(r[k],e,y))

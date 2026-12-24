"""Part A (plan 7): informed repairs of 16 models. Exact McNemar, Holm over the models."""
import numpy as np,json,os;from ana6 import mc,holm
M=[f'P_{n}_{b}_0' for n in('efficientnet_lite0','mobilenetv2_100','mobilenetv2_140') for b in(6,7)]+[f'F_{s}' for s in range(5)]+[f'G_{s}' for s in range(5)];M=[m for m in M if os.path.exists(f'out/{m}.npz')];R={}
for m in M:
    q=np.load(f'out/{m}.npz');h=slice(int(q['split'][:2].sum()),None);y=q['y'][h];s=q['scalpel'][h];R[m]={k:(100*np.mean(q[k][h]==y),mc(q[k][h],s,y)) for k in q.files if k in('orig','scalpel','finetune','bias only','per-channel','float')};R[m]['repair']=json.load(open(f'out/{m}.json'))['repair']
for k in('orig','finetune','bias only','per-channel','float'):
    t=[m for m in M if k in R[m]]
    for m,v in zip(t,holm([R[m][k][1] for m in t])): R[m][k]=(R[m][k][0],v)
if __name__=='__main__':
    print(len(M),'models')
    for m in M: print(m,'|',R[m]['repair'],'| scalpel %.1f'%R[m]['scalpel'][0],' '.join('| %s %.1f (p=%.1g)'%(k,*R[m][k]) for k in('orig','finetune','bias only','per-channel','float') if k in R[m]))
    for c in 'PFG': t=[m for m in M if m[0]==c];print(c,' '.join('%s %.1f'%(k,np.mean([R[m][k][0] for m in t])) for k in('orig','scalpel','finetune','bias only','per-channel','float') if k in R[t[0]]))
